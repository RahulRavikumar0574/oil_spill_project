import os
import shutil
import matplotlib
matplotlib.use('Agg')
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from flask import Flask, render_template, request
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score

# Flask app
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
# Prediction threshold (probability). You can tune this (try 0.1–0.5)
PRED_THRESHOLD = 0.05
MIN_COMPONENT_AREA = 20  # min pixels to keep after thresholding (lower to avoid removing small spills)
DILATE_ITER = 1  # small dilation to strengthen boundaries

# Load U-Net model
from train_unet import UNet, IMAGE_SIZE, DEVICE
model = UNet().to(DEVICE)
model.load_state_dict(torch.load("unet_model.pth", map_location=DEVICE))
model.eval()

def resolve_mask_path(image_filename: str, uploaded_gt_path: str | None = None) -> str | None:
    # Prefer uploaded mask if present
    if uploaded_gt_path and os.path.exists(uploaded_gt_path):
        return uploaded_gt_path
    base, _ = os.path.splitext(image_filename)
    candidates = [
        image_filename,
        f"{base}.png",
        f"{base}.jpg",
        f"{base}.jpeg",
        f"{base}.bmp",
        f"{base}.tif",
        f"{base}.tiff",
    ]
    for cand in candidates:
        p = os.path.join("dataset/test/labels", cand)
        if os.path.exists(p):
            return p
    return None

# Helper to preprocess image
def preprocess_image(path):
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    tensor = torch.tensor(img.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
    return tensor.to(DEVICE), img

def tta_predict_prob(tensor: torch.Tensor) -> np.ndarray:
    """Run simple TTA (flip augmentations) and average probabilities.
    Returns HxW numpy array in [0,1]."""
    with torch.no_grad():
        # original
        logits = model(tensor)
        probs = torch.sigmoid(logits)

        # horizontal flip
        t_h = torch.flip(tensor, dims=[-1])
        p_h = torch.sigmoid(model(t_h))
        p_h = torch.flip(p_h, dims=[-1])

        # vertical flip
        t_v = torch.flip(tensor, dims=[-2])
        p_v = torch.sigmoid(model(t_v))
        p_v = torch.flip(p_v, dims=[-2])

        # hv flip
        t_hv = torch.flip(tensor, dims=[-2, -1])
        p_hv = torch.sigmoid(model(t_hv))
        p_hv = torch.flip(p_hv, dims=[-2, -1])

        p_mean = (probs + p_h + p_v + p_hv) / 4.0
        pred_prob = p_mean.cpu().numpy()[0, 0]
        return pred_prob

def postprocess_binary_mask(bin_mask: np.ndarray) -> np.ndarray:
    # bin_mask: 0/1 array
    bin_mask = bin_mask.astype(np.uint8)
    # Morphological open then close to remove noise and fill small holes
    kernel = np.ones((3, 3), np.uint8)
    bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    # Remove small connected components
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
    out = np.zeros_like(bin_mask)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= MIN_COMPONENT_AREA:
            out[labels == i] = 1
    # Light dilation to strengthen thin boundaries
    if DILATE_ITER > 0:
        out = cv2.dilate(out, kernel, iterations=DILATE_ITER)
    return out

# Home route
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        # Save uploaded image
        file = request.files['image']
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(file_path)

        # Optional ground-truth mask upload
        gt_upload = request.files.get('gt_mask')
        gt_upload_path = None
        if gt_upload and gt_upload.filename:
            gt_upload_path = os.path.join(app.config['UPLOAD_FOLDER'], "gt_" + gt_upload.filename)
            gt_upload.save(gt_upload_path)

        # Preprocess
        tensor, original_img = preprocess_image(file_path)

        # Predict probabilities with TTA for smoother maps
        pred_prob = tta_predict_prob(tensor)

        # Save probability map to allow re-thresholding
        prob_path = os.path.join(app.config['UPLOAD_FOLDER'], "prob_" + os.path.splitext(file.filename)[0] + ".npy")
        np.save(prob_path, pred_prob)

        # Threshold and postprocess
        pred_bin = (pred_prob > PRED_THRESHOLD).astype(np.uint8)
        # Initial upload defaults to enabling postprocess
        postprocess_enabled = True
        if postprocess_enabled:
            pred_bin = postprocess_binary_mask(pred_bin)
        pred_mask = pred_bin.astype(np.uint8) * 255

        # Build visualization overlays on the original image
        vis_path = os.path.join(app.config['UPLOAD_FOLDER'], "pred_vis_" + file.filename)
        heat_path = os.path.join(app.config['UPLOAD_FOLDER'], "pred_heat_" + file.filename)
        # Contour overlay
        overlay = original_img.copy()
        contours, _ = cv2.findContours(pred_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (255, 0, 0), 2)  # red contours
        blended = cv2.addWeighted(original_img, 0.7, overlay, 0.3, 0)
        cv2.imwrite(vis_path, cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))
        # Heatmap overlay
        heat = (pred_prob * 255.0).astype(np.uint8)
        heat_c = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
        heat_blend = cv2.addWeighted(cv2.cvtColor(original_img, cv2.COLOR_RGB2BGR), 0.6, heat_c, 0.4, 0)
        cv2.imwrite(heat_path, heat_blend)
        # Also save raw binary mask if needed
        pred_path = os.path.join(app.config['UPLOAD_FOLDER'], "pred_" + file.filename)
        cv2.imwrite(pred_path, pred_mask)

        # Resolve ground-truth mask path (uploaded has priority; else try multiple extensions)
        mask_path = resolve_mask_path(file.filename, gt_upload_path)

        if mask_path and os.path.exists(mask_path):
            gt_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            gt_mask = cv2.resize(gt_mask, (IMAGE_SIZE, IMAGE_SIZE))
            gt_mask_bin = (gt_mask > 127).astype(np.uint8)

            gt_pos_px = int(np.sum(gt_mask_bin > 0))
            pred_pos_px = int(np.sum(pred_bin > 0))
            acc = accuracy_score(gt_mask_bin.flatten(), pred_bin.flatten())
            prec = precision_score(gt_mask_bin.flatten(), pred_bin.flatten(), zero_division=0)
            rec = recall_score(gt_mask_bin.flatten(), pred_bin.flatten(), zero_division=0)
            f1 = f1_score(gt_mask_bin.flatten(), pred_bin.flatten(), zero_division=0)

            cm = confusion_matrix(gt_mask_bin.flatten(), pred_bin.flatten())
            cm_path = os.path.join(app.config['UPLOAD_FOLDER'], "cm_" + file.filename)
            plt.figure(figsize=(4,4))
            plt.imshow(cm, cmap='Blues')
            plt.title("Confusion Matrix")
            plt.colorbar()
            plt.savefig(cm_path)
            plt.close()

            # Prepare a web-servable copy of the GT mask under /static/uploads
            display_gt_path = os.path.join(app.config['UPLOAD_FOLDER'], "gt_display_" + os.path.basename(mask_path))
            try:
                shutil.copyfile(mask_path, display_gt_path)
            except Exception:
                cv2.imwrite(display_gt_path, gt_mask)
        else:
            acc = prec = rec = f1 = None
            cm_path = None
            gt_pos_px = None
            pred_pos_px = int(np.sum(pred_bin > 0))
            mask_path = None
            display_gt_path = None

        oil_pixels = int(np.sum(pred_bin > 0))
        total_pixels = IMAGE_SIZE * IMAGE_SIZE
        oil_ratio = oil_pixels / total_pixels
        if oil_ratio > 0.5:
            risk = "High"
        elif oil_ratio > 0.2:
            risk = "Medium"
        else:
            risk = "Low"

        # Diagnostics
        prob_min = float(pred_prob.min())
        prob_max = float(pred_prob.max())
        prob_mean = float(pred_prob.mean())

        return render_template("result.html",
                               original=file_path,
                               pred=vis_path,
                               pred_heat=heat_path,
                               pred_mask_path=pred_path,
                               mask=display_gt_path if (display_gt_path and os.path.exists(display_gt_path)) else None,
                               acc=round(acc, 4) if acc is not None else None,
                               prec=round(prec, 4) if prec is not None else None,
                               rec=round(rec, 4) if rec is not None else None,
                               f1=round(f1, 4) if f1 is not None else None,
                               cm_path=cm_path,
                               risk=risk,
                               threshold=PRED_THRESHOLD,
                               prob_min=prob_min,
                               prob_max=prob_max,
                               prob_mean=prob_mean,
                               gt_pos_px=gt_pos_px,
                               pred_pos_px=pred_pos_px,
                               filename=file.filename,
                               prob_path=prob_path,
                               gt_mask_path=gt_upload_path,
                               postprocess=1 if postprocess_enabled else 0)
    return render_template("index.html")


@app.route('/rethreshold', methods=['POST'])
def rethreshold():
    # Recompute prediction mask and metrics from saved probabilities using a new threshold
    filename = request.form['filename']
    prob_path = request.form['prob_path']
    new_threshold = float(request.form['threshold'])
    gt_mask_path = request.form.get('gt_mask_path')
    postprocess_flag = request.form.get('postprocess')
    postprocess_enabled = True if postprocess_flag == '1' else False

    pred_prob = np.load(prob_path)

    pred_bin = (pred_prob > new_threshold).astype(np.uint8)
    if postprocess_enabled:
        pred_bin = postprocess_binary_mask(pred_bin)
    pred_mask = pred_bin.astype(np.uint8) * 255

    # Build visualization overlays
    vis_path = os.path.join(app.config['UPLOAD_FOLDER'], "pred_vis_" + filename)
    heat_path = os.path.join(app.config['UPLOAD_FOLDER'], "pred_heat_" + filename)
    # Reload original resized image for blending
    original_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    original_img = cv2.cvtColor(cv2.imread(original_path), cv2.COLOR_BGR2RGB)
    overlay = original_img.copy()
    contours, _ = cv2.findContours(pred_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 0, 0), 2)
    blended = cv2.addWeighted(original_img, 0.7, overlay, 0.3, 0)
    cv2.imwrite(vis_path, cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))
    heat = (pred_prob * 255.0).astype(np.uint8)
    heat_c = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    heat_blend = cv2.addWeighted(cv2.cvtColor(original_img, cv2.COLOR_RGB2BGR), 0.6, heat_c, 0.4, 0)
    cv2.imwrite(heat_path, heat_blend)
    # Save raw binary mask too
    pred_path = os.path.join(app.config['UPLOAD_FOLDER'], "pred_" + filename)
    cv2.imwrite(pred_path, pred_mask)

    # Resolve original and mask paths
    original_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)

    # Determine mask: uploaded takes precedence, else dataset (try common extensions)
    mask_path = resolve_mask_path(filename, gt_mask_path)

    if mask_path and os.path.exists(mask_path):
        gt_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        gt_mask = cv2.resize(gt_mask, (IMAGE_SIZE, IMAGE_SIZE))
        gt_mask_bin = (gt_mask > 127).astype(np.uint8)

        gt_pos_px = int(np.sum(gt_mask_bin > 0))
        pred_pos_px = int(np.sum(pred_bin > 0))
        acc = accuracy_score(gt_mask_bin.flatten(), pred_bin.flatten())
        prec = precision_score(gt_mask_bin.flatten(), pred_bin.flatten(), zero_division=0)
        rec = recall_score(gt_mask_bin.flatten(), pred_bin.flatten(), zero_division=0)
        f1 = f1_score(gt_mask_bin.flatten(), pred_bin.flatten(), zero_division=0)

        cm = confusion_matrix(gt_mask_bin.flatten(), pred_bin.flatten())
        cm_path = os.path.join(app.config['UPLOAD_FOLDER'], "cm_" + filename)
        plt.figure(figsize=(4,4))
        plt.imshow(cm, cmap='Blues')
        plt.title("Confusion Matrix")
        plt.colorbar()
        plt.savefig(cm_path)
        plt.close()

        # Prepare a web-servable copy of the GT mask under /static/uploads
        display_gt_path = os.path.join(app.config['UPLOAD_FOLDER'], "gt_display_" + os.path.basename(mask_path))
        try:
            shutil.copyfile(mask_path, display_gt_path)
        except Exception:
            cv2.imwrite(display_gt_path, gt_mask)
    else:
        acc = prec = rec = f1 = None
        cm_path = None
        gt_pos_px = None
        pred_pos_px = int(np.sum(pred_bin > 0))
        mask_path = None
        display_gt_path = None

    oil_pixels = int(np.sum(pred_bin > 0))
    total_pixels = IMAGE_SIZE * IMAGE_SIZE
    oil_ratio = oil_pixels / total_pixels
    if oil_ratio > 0.5:
        risk = "High"
    elif oil_ratio > 0.2:
        risk = "Medium"
    else:
        risk = "Low"

    # Diagnostics
    prob_min = float(pred_prob.min())
    prob_max = float(pred_prob.max())
    prob_mean = float(pred_prob.mean())

    return render_template("result.html",
                           original=original_path,
                           pred=vis_path,
                           pred_heat=heat_path,
                           pred_mask_path=pred_path,
                           mask=display_gt_path if (display_gt_path and os.path.exists(display_gt_path)) else None,
                           acc=round(acc, 4) if acc is not None else None,
                           prec=round(prec, 4) if prec is not None else None,
                           rec=round(rec, 4) if rec is not None else None,
                           f1=round(f1, 4) if f1 is not None else None,
                           cm_path=cm_path,
                           risk=risk,
                           threshold=new_threshold,
                           prob_min=prob_min,
                           prob_max=prob_max,
                           prob_mean=prob_mean,
                           gt_pos_px=gt_pos_px,
                           pred_pos_px=pred_pos_px,
                           filename=filename,
                           prob_path=prob_path,
                           gt_mask_path=gt_mask_path,
                           postprocess=1 if postprocess_enabled else 0)


if __name__ == "__main__":
    app.run(debug=True)
