"""Local GUI for the image, video, metric, point-cloud, and research workflows."""

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

import cv2
import gradio as gr
import numpy as np
from PIL import Image
from gui_models import (
    RELATIVE_MODELS,
    ROOT,
    checkpoint_path,
    colorize_depth,
    clear_model_cache,
    load_model,
    normalize_depth,
    predict_depth,
)
from relative_depth_processing import process_relative_image, process_relative_image_batch


CSS = """
.gradio-container { max-width: 1380px !important; margin: 0 auto !important; }
.app-header { padding: 1.1rem 0 1.3rem; }
.app-header h1 { margin: 0 0 .35rem; font-size: 1.8rem; letter-spacing: -.035em; }
.app-header p { margin: 0; color: #64748b; font-size: 1rem; }
.panel-title { margin: 0 0 .75rem; font-size: 1.05rem; font-weight: 600; }
footer { display: none !important; }
@media (max-width: 760px) { .app-header { padding: .5rem 0 1rem; } }
"""

RELATIVE_CHOICES = list(RELATIVE_MODELS)
ENCODER_FOR_LABEL = {label: model[0] for label, model in RELATIVE_MODELS.items()}
METRIC_ENCODERS = ["Small (vits)", "Base (vitb)", "Large (vitl)"]
METRIC_ENCODER_FOR_LABEL = {label: label.split("(")[1][:-1] for label in METRIC_ENCODERS}
DATASET_FOR_LABEL = {"Indoor · Hypersim (up to 20 m)": "hypersim", "Outdoor · Virtual KITTI 2 (up to 80 m)": "vkitti"}
_training_process = None


def _ensure_no_training():
    if _training_process is not None and _training_process.poll() is None:
        raise gr.Error("Metric fine-tuning is using the GPU. Wait for it to finish before running inference.")


def _temporary_file(suffix, prefix="depthwise_"):
    handle, path = tempfile.mkstemp(prefix=prefix, suffix=suffix)
    os.close(handle)
    return path


def run_relative_image(image, model_label, input_size, progress=gr.Progress()):
    _ensure_no_training()
    if image is None:
        raise gr.Error("Upload a photo first.")
    encoder = ENCODER_FOR_LABEL[model_label]
    try:
        result = process_relative_image(
            image,
            encoder,
            input_size,
            predictor=predict_depth,
            progress=progress,
        )
    except Exception as error:
        raise gr.Error(str(error)) from error
    return (
        (image, result.color),
        result.color_path,
        result.gray_path,
        result.gray_16_path,
        result.raw_path,
    )


def _image_paths(files):
    if not files:
        raise gr.Error("Choose one or more images first.")
    if isinstance(files, str):
        return [files]
    return [str(item.name if hasattr(item, "name") else item) for item in files]


def run_image_batch(files, model_label, input_size, kind="relative", dataset="hypersim", progress=gr.Progress()):
    _ensure_no_training()
    paths = _image_paths(files)
    if kind == "relative":
        encoder = ENCODER_FOR_LABEL[model_label]
        try:
            return process_relative_image_batch(
                paths,
                encoder,
                input_size,
                predictor=predict_depth,
                progress=progress,
            )
        except Exception as error:
            raise gr.Error(str(error)) from error

    encoder = METRIC_ENCODER_FOR_LABEL[model_label]
    output_path = _temporary_file(".zip")
    palette = "Spectral"
    try:
        with tempfile.TemporaryDirectory(prefix="depthwise-batch-") as scratch:
            with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as archive:
                for index, source_path in enumerate(paths):
                    with Image.open(source_path) as source:
                        image = np.asarray(source.convert("RGB"))
                    depth = predict_depth(
                        image,
                        kind,
                        encoder,
                        dataset,
                        int(input_size),
                        progress=progress,
                    )
                    stem = f"{index + 1:03d}_{Path(source_path).stem}"
                    normalized = normalize_depth(depth)[1]
                    gray = np.round(normalized * 255).astype(np.uint8)
                    color = colorize_depth(depth, palette)
                    color_path = Path(scratch) / f"{stem}_color.png"
                    gray_path = Path(scratch) / f"{stem}_gray.png"
                    Image.fromarray(color).save(color_path)
                    Image.fromarray(gray).save(gray_path)
                    archive.write(color_path, color_path.name)
                    archive.write(gray_path, gray_path.name)
                    if kind == "metric":
                        raw_path = Path(scratch) / f"{stem}_meters.npy"
                        np.save(raw_path, np.asarray(depth, dtype=np.float32))
                        archive.write(raw_path, raw_path.name)
                    else:
                        depth16_path = Path(scratch) / f"{stem}_16bit.png"
                        Image.fromarray(np.round(normalized * 65535).astype(np.uint16)).save(depth16_path)
                        archive.write(depth16_path, depth16_path.name)
                    progress((index + 1) / len(paths), desc=f"Processed {index + 1} of {len(paths)} images")
    except Exception as error:
        Path(output_path).unlink(missing_ok=True)
        raise gr.Error(str(error)) from error
    return output_path


def run_video(video_path, model_label, input_size, output_style, palette_name, progress=gr.Progress()):
    _ensure_no_training()
    if not video_path:
        raise gr.Error("Upload a video first.")
    encoder = ENCODER_FOR_LABEL[model_label]
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise gr.Error("This video could not be opened. Try an MP4, MOV, or AVI file.")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS) or 24.0
    output_only = output_style == "Depth only"
    output_width = width if output_only else width * 2 + 32
    output_path = _temporary_file(".mp4")
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (output_width, height))
    if not writer.isOpened():
        capture.release()
        raise gr.Error("The video writer could not be started for this format.")

    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            depth = predict_depth(frame[:, :, ::-1], "relative", encoder, input_size=int(input_size), progress=progress)
            if palette_name == "Grayscale":
                gray = np.round(normalize_depth(depth)[1] * 255).astype(np.uint8)
                depth_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            else:
                depth_bgr = colorize_depth(depth, "Spectral_r")[:, :, ::-1].copy()
            if output_only:
                result_frame = depth_bgr
            else:
                gutter = np.full((height, 32, 3), 248, dtype=np.uint8)
                result_frame = cv2.hconcat((frame, gutter, depth_bgr))
            writer.write(result_frame)
            frame_index += 1
            if progress and frame_count:
                progress(min(frame_index / frame_count, 1.0), desc=f"Processed {frame_index} of {frame_count} frames")
    except Exception as error:
        capture.release()
        writer.release()
        Path(output_path).unlink(missing_ok=True)
        raise gr.Error(str(error)) from error
    capture.release()
    writer.release()
    if frame_index == 0:
        Path(output_path).unlink(missing_ok=True)
        raise gr.Error("No frames were decoded from this video.")
    return output_path


def run_video_batch(files, model_label, input_size, output_style, palette_name, progress=gr.Progress()):
    paths = _image_paths(files)
    archive_path = _temporary_file(".zip", prefix="depth_videos_")
    try:
        with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
            for index, video_path in enumerate(paths):
                result_path = run_video(video_path, model_label, input_size, output_style, palette_name, progress=None)
                output_name = f"{index + 1:03d}_{Path(video_path).stem}_depth.mp4"
                archive.write(result_path, output_name)
                Path(result_path).unlink(missing_ok=True)
                progress((index + 1) / len(paths), desc=f"Processed {index + 1} of {len(paths)} videos")
    except Exception as error:
        Path(archive_path).unlink(missing_ok=True)
        raise gr.Error(str(error)) from error
    return archive_path


def _write_point_cloud(image_rgb, depth_meters, focal_x, focal_y, max_points=150_000):
    height, width = depth_meters.shape
    focal_x, focal_y = float(focal_x), float(focal_y)
    if focal_x <= 0 or focal_y <= 0:
        raise gr.Error("Focal lengths must be greater than zero.")
    stride = max(1, int(np.ceil(np.sqrt((height * width) / max_points))))
    z = np.asarray(depth_meters, dtype=np.float32)[::stride, ::stride]
    rgb = np.asarray(image_rgb, dtype=np.uint8)[::stride, ::stride]
    sample_height, sample_width = z.shape
    valid = np.isfinite(z) & (z > 0)
    v, u = np.indices((sample_height, sample_width), dtype=np.float32)
    u *= stride
    v *= stride
    x = (u - width / 2) * z / focal_x
    y = (height / 2 - v) * z / focal_y
    points = np.stack((x[valid], y[valid], z[valid]), axis=1)
    colors = rgb[valid]
    if len(points) > max_points:
        selection = np.linspace(0, len(points) - 1, max_points, dtype=np.int32)
        points = points[selection]
        colors = colors[selection]
    vertices = np.empty(
        len(points),
        dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")],
    )
    vertices["x"], vertices["y"], vertices["z"] = points.T
    vertices["red"], vertices["green"], vertices["blue"] = colors.T
    path = _temporary_file(".ply")
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(vertices)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    with open(path, "wb") as point_file:
        point_file.write(header.encode("ascii"))
        vertices.tofile(point_file)
    return path


def run_metric_image(image, model_label, dataset_label, input_size, export_cloud, focal_x, focal_y, progress=gr.Progress()):
    _ensure_no_training()
    if image is None:
        raise gr.Error("Upload a photo first.")
    dataset = DATASET_FOR_LABEL[dataset_label]
    encoder = METRIC_ENCODER_FOR_LABEL[model_label]
    try:
        depth = predict_depth(image, "metric", encoder, dataset, int(input_size), progress)
        palette = "Spectral"
        color = colorize_depth(depth, palette)
        color_path = _temporary_file(".png")
        meters_path = _temporary_file(".npy")
        Image.fromarray(color).save(color_path)
        np.save(meters_path, np.asarray(depth, dtype=np.float32))
        point_cloud_path = _write_point_cloud(image, depth, focal_x, focal_y) if export_cloud else None
    except Exception as error:
        raise gr.Error(str(error)) from error
    status = f"Estimated depth range: {float(np.nanmin(depth)):.2f}–{float(np.nanmax(depth)):.2f} m."
    if point_cloud_path:
        status += " Interactive 3D preview ready; drag to orbit and scroll to zoom."
    return color, color_path, meters_path, point_cloud_path, point_cloud_path, status


def _safe_extract(zip_path, destination):
    root = Path(destination).resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            path = PurePosixPath(member.filename)
            if path.is_absolute() or ".." in path.parts:
                continue
            target = (root / Path(*path.parts)).resolve()
            if target != root and root not in target.parents:
                continue
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)


def evaluate_da2k(zip_path, model_label, input_size, progress=gr.Progress()):
    _ensure_no_training()
    if not zip_path:
        raise gr.Error("Upload a DA-2K dataset ZIP first.")
    encoder = ENCODER_FOR_LABEL[model_label]
    category_names = {"indoor", "outdoor", "non_real", "transparent_reflective", "adverse_style", "aerial", "underwater", "object"}
    correct_by_scene = {}
    totals_by_scene = {}
    processed_images = 0
    skipped_images = []
    try:
        with tempfile.TemporaryDirectory(prefix="da2k-") as scratch:
            _safe_extract(zip_path, scratch)
            archive_root = Path(scratch)
            annotation_files = list(archive_root.rglob("annotations.json"))
            if not annotation_files:
                raise gr.Error("The ZIP does not contain annotations.json.")
            annotation_path = annotation_files[0]
            with annotation_path.open("r", encoding="utf-8") as handle:
                annotations = json.load(handle)
            if not isinstance(annotations, dict) or not annotations:
                raise gr.Error("annotations.json has no image annotations.")

            try:
                load_model("relative", encoder, progress=progress)
            except Exception as error:
                raise gr.Error(str(error)) from error

            items = list(annotations.items())
            for image_index, (image_key, pairs) in enumerate(items):
                key_path = PurePosixPath(str(image_key))
                if key_path.is_absolute() or ".." in key_path.parts:
                    skipped_images.append(str(image_key))
                    continue
                candidates = [annotation_path.parent / Path(*key_path.parts), archive_root / Path(*key_path.parts)]
                candidates.extend(parent / Path(*key_path.parts) for parent in annotation_path.parents if parent != archive_root)
                image_path = next((candidate for candidate in candidates if candidate.is_file()), None)
                if image_path is None:
                    matches = list(archive_root.rglob(key_path.name))
                    image_path = matches[0] if matches else None
                if image_path is None:
                    skipped_images.append(str(image_key))
                    continue

                image_bgr = cv2.imread(str(image_path))
                if image_bgr is None:
                    skipped_images.append(str(image_key))
                    continue
                depth = predict_depth(image_bgr[:, :, ::-1], "relative", encoder, int(input_size))
                parts = set(key_path.parts)
                scene = next((name for name in category_names if name in parts), "all scenes")
                for pair in pairs:
                    point1 = pair["point1"]
                    point2 = pair["point2"]
                    y1, x1 = int(point1[0]), int(point1[1])
                    y2, x2 = int(point2[0]), int(point2[1])
                    if not (0 <= y1 < depth.shape[0] and 0 <= x1 < depth.shape[1] and 0 <= y2 < depth.shape[0] and 0 <= x2 < depth.shape[1]):
                        continue
                    closer = pair.get("closer_point", "point1")
                    predicted = "point1" if depth[y1, x1] > depth[y2, x2] else "point2"
                    totals_by_scene[scene] = totals_by_scene.get(scene, 0) + 1
                    correct_by_scene[scene] = correct_by_scene.get(scene, 0.0) + (1.0 if predicted == closer else 0.0)
                processed_images += 1
                progress((image_index + 1) / len(items), desc=f"Evaluated {image_index + 1} of {len(items)} images")

    except gr.Error:
        raise
    except Exception as error:
        raise gr.Error(f"Could not evaluate this DA-2K archive: {error}") from error

    total_pairs = sum(totals_by_scene.values())
    if total_pairs == 0:
        raise gr.Error("No valid annotated point pairs were found in the archive.")
    rows = []
    total_correct = sum(correct_by_scene.values())
    for scene in sorted(totals_by_scene):
        total = totals_by_scene[scene]
        rows.append([scene, int(correct_by_scene[scene]), total, round(100 * correct_by_scene[scene] / total, 2)])
    rows.append(["OVERALL", int(total_correct), total_pairs, round(100 * total_correct / total_pairs, 2)])

    csv_path = _temporary_file(".csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Scene", "Correct pairs", "Total pairs", "Accuracy (%)"])
        writer.writerows(rows)
    status = f"Evaluated {processed_images} images and {total_pairs} point pairs."
    if skipped_images:
        status += f" Skipped {len(skipped_images)} images not found in the ZIP."
    return status, rows, csv_path


def _validate_split_list(file_path):
    if not file_path or not Path(file_path).is_file():
        raise gr.Error("Upload both training and validation split-list files.")
    with open(file_path, "r", encoding="utf-8") as handle:
        lines = [line.strip() for line in handle if line.strip()]
    if not lines:
        raise gr.Error(f"{Path(file_path).name} is empty.")
    for line in lines[:3]:
        fields = line.split()
        if len(fields) < 2 or not Path(fields[0]).is_file() or not Path(fields[1]).is_file():
            raise gr.Error("The split lists must contain existing image and depth paths on each line.")
    return len(lines)


def launch_metric_training(train_list, val_list, dataset_label, encoder_label, epochs, batch_size, image_size, learning_rate, output_dir):
    global _training_process
    if _training_process is not None and _training_process.poll() is None:
        raise gr.Error(f"Training is already running (PID {_training_process.pid}).")
    train_count = _validate_split_list(train_list)
    val_count = _validate_split_list(val_list)
    dataset = DATASET_FOR_LABEL[dataset_label]
    encoder = METRIC_ENCODER_FOR_LABEL[encoder_label]
    if not __import__("torch").cuda.is_available():
        raise gr.Error("Metric fine-tuning requires a CUDA GPU; none is available.")
    clear_model_cache()
    try:
        pretrained = checkpoint_path("relative", encoder)
    except Exception as error:
        raise gr.Error(f"Could not obtain the pretrained encoder: {error}") from error

    save_path = Path(output_dir)
    if not save_path.is_absolute():
        save_path = ROOT / save_path
    save_path.mkdir(parents=True, exist_ok=True)
    log_path = save_path / "training.log"
    command = [
        sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=1", "train.py",
        "--epochs", str(int(epochs)), "--encoder", encoder, "--bs", str(int(batch_size)),
        "--lr", str(float(learning_rate)), "--save-path", str(save_path), "--dataset", dataset,
        "--img-size", str(int(image_size)), "--min-depth", "0.001",
        "--max-depth", "20" if dataset == "hypersim" else "80",
        "--pretrained-from", str(pretrained), "--train-list", str(Path(train_list).resolve()),
        "--val-list", str(Path(val_list).resolve()),
    ]
    log_handle = open(log_path, "w", encoding="utf-8")
    try:
        _training_process = subprocess.Popen(
            command,
            cwd=ROOT / "metric_depth",
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    except Exception:
        log_handle.close()
        raise
    log_handle.close()
    status = (
        f"Training started (PID {_training_process.pid}) using one GPU and {encoder}. "
        f"Split lists contain {train_count} training and {val_count} validation rows."
    )
    return status, str(log_path)


def read_training_log(log_path):
    if not log_path or not Path(log_path).is_file():
        return "No training log yet."
    lines = Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines()
    log_text = "\n".join(lines[-50:]) or "Training has started; waiting for the first log lines."
    if _training_process is not None:
        if _training_process.poll() is None:
            log_text += "\n\nTraining is still running."
        else:
            log_text += f"\n\nTraining finished with exit code {_training_process.returncode}."
    return log_text


def _header():
    return gr.Markdown(
        "# DepthWise\n\nImages, video, metric depth, 3D point clouds, evaluation, and fine-tuning.",
        elem_classes="app-header",
    )


with gr.Blocks(title="DepthWise") as demo:
    _header()

    gr.Markdown(
        "Model weights download from the official Hugging Face repositories the first time you use a model. "
        "This computer has a 4 GB GPU; Small is the safest choice, while larger models may run out of memory."
    )

    with gr.Tab("Images"):
        with gr.Tabs():
            with gr.Tab("Single image"):
                with gr.Row():
                    with gr.Column(scale=1, min_width=320):
                        gr.Markdown("### Photo", elem_classes="panel-title")
                        relative_image = gr.Image(label="Upload or paste an image", type="numpy", height=440, sources=["upload", "clipboard"])
                        relative_model = gr.Dropdown(RELATIVE_CHOICES, value=RELATIVE_CHOICES[0], label="Relative-depth model")
                        relative_size = gr.Slider(224, 840, value=518, step=14, label="Inference size")
                        relative_submit = gr.Button("Compute relative depth", variant="primary", size="lg")
                    with gr.Column(scale=1, min_width=320):
                        gr.Markdown("### Compare", elem_classes="panel-title")
                        relative_slider = gr.ImageSlider(label="Drag the divider", slider_position=50, height=440)
                        with gr.Accordion("Download results", open=False):
                            relative_color_file = gr.File(label="Colorized preview")
                            relative_gray_file = gr.File(label="Grayscale · 8-bit")
                            relative_16_file = gr.File(label="Grayscale · 16-bit")
                            relative_float_file = gr.File(label="Raw predictions · NumPy")
                relative_submit.click(
                    run_relative_image,
                    [relative_image, relative_model, relative_size],
                    [relative_slider, relative_color_file, relative_gray_file, relative_16_file, relative_float_file],
                )
                with gr.Accordion("Try a sample photo", open=False):
                    examples = sorted((ROOT / "assets" / "examples").glob("*"))
                    gr.Examples(examples=[str(path) for path in examples[:8]], inputs=[relative_image])

            with gr.Tab("Batch images"):
                gr.Markdown("Upload several images at once. The ZIP contains color, grayscale, and depth exports for each image.")
                batch_images = gr.File(label="Image files", file_count="multiple", type="filepath", file_types=["image"])
                with gr.Row():
                    batch_model = gr.Dropdown(RELATIVE_CHOICES, value=RELATIVE_CHOICES[0], label="Relative-depth model")
                    batch_size = gr.Slider(224, 840, value=518, step=14, label="Inference size")
                batch_submit = gr.Button("Process image batch", variant="primary")
                batch_output = gr.File(label="Depth maps ZIP")
                batch_submit.click(run_image_batch, [batch_images, batch_model, batch_size], [batch_output])

    with gr.Tab("Video"):
        gr.Markdown("Estimate depth frame by frame. Longer or higher-resolution videos take more time.")
        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                video_input = gr.Video(label="Input video", sources=["upload"])
                video_model = gr.Dropdown(RELATIVE_CHOICES, value=RELATIVE_CHOICES[0], label="Relative-depth model")
                video_size = gr.Slider(224, 840, value=518, step=14, label="Inference size")
                video_style = gr.Radio(["Side by side", "Depth only"], value="Side by side", label="Output layout")
                video_palette = gr.Radio(["Color", "Grayscale"], value="Color", label="Depth appearance")
                video_submit = gr.Button("Process video", variant="primary")
            with gr.Column(scale=1, min_width=320):
                video_output = gr.Video(label="Depth video")
        video_submit.click(run_video, [video_input, video_model, video_size, video_style, video_palette], [video_output])
        with gr.Accordion("Batch video processing", open=False):
            video_batch_files = gr.File(label="Video files", file_count="multiple", type="filepath", file_types=["video"])
            with gr.Row():
                video_batch_model = gr.Dropdown(RELATIVE_CHOICES, value=RELATIVE_CHOICES[0], label="Relative-depth model")
                video_batch_size = gr.Slider(224, 840, value=518, step=14, label="Inference size")
                video_batch_style = gr.Radio(["Side by side", "Depth only"], value="Side by side", label="Output layout")
                video_batch_palette = gr.Radio(["Color", "Grayscale"], value="Color", label="Depth appearance")
            video_batch_submit = gr.Button("Process video batch", variant="primary")
            video_batch_output = gr.File(label="Depth videos ZIP")
            video_batch_submit.click(
                run_video_batch,
                [video_batch_files, video_batch_model, video_batch_size, video_batch_style, video_batch_palette],
                [video_batch_output],
            )

    with gr.Tab("Metric depth & 3D"):
        gr.Markdown("Metric models estimate depth in meters. Hypersim is trained for indoor scenes; Virtual KITTI 2 is trained for outdoor scenes.")
        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                metric_image = gr.Image(label="Upload an image", type="numpy", height=400, sources=["upload", "clipboard"])
                metric_dataset = gr.Dropdown(list(DATASET_FOR_LABEL), value="Indoor · Hypersim (up to 20 m)", label="Scene model")
                metric_model = gr.Dropdown(METRIC_ENCODERS, value=METRIC_ENCODERS[0], label="Metric model scale")
                metric_size = gr.Slider(224, 840, value=518, step=14, label="Inference size")
                cloud_checkbox = gr.Checkbox(
                    label="Build interactive 3D preview and export point cloud (.ply)",
                    value=True,
                )
                with gr.Row():
                    focal_x = gr.Number(value=470.4, label="Horizontal focal length (px)", minimum=1)
                    focal_y = gr.Number(value=470.4, label="Vertical focal length (px)", minimum=1)
                metric_submit = gr.Button("Estimate metric depth", variant="primary")
            with gr.Column(scale=1, min_width=320):
                with gr.Tabs():
                    with gr.Tab("Depth map"):
                        metric_preview = gr.Image(label="Colorized depth preview", height=400)
                    with gr.Tab("Interactive 3D"):
                        metric_point_cloud = gr.Model3D(
                            label="Metric point cloud",
                            display_mode="point_cloud",
                            clear_color=(0.055, 0.063, 0.085, 1.0),
                            height=400,
                        )
                        gr.Markdown("Drag to orbit · scroll to zoom · right-drag to pan. The preview is sampled to 150,000 points for smooth interaction.")
                metric_status = gr.Markdown()
                with gr.Accordion("Download outputs", open=False):
                    metric_color_file = gr.File(label="Colorized depth map")
                    metric_numpy_file = gr.File(label="Depth values in meters · NumPy")
                    cloud_file = gr.File(label="3D point cloud · PLY · up to 150,000 points")
        metric_submit.click(
            run_metric_image,
            [metric_image, metric_model, metric_dataset, metric_size, cloud_checkbox, focal_x, focal_y],
            [metric_preview, metric_color_file, metric_numpy_file, metric_point_cloud, cloud_file, metric_status],
        )
        with gr.Accordion("Metric-depth batch processing", open=False):
            metric_batch_files = gr.File(label="Image files", file_count="multiple", type="filepath", file_types=["image"])
            with gr.Row():
                metric_batch_dataset = gr.Dropdown(list(DATASET_FOR_LABEL), value="Indoor · Hypersim (up to 20 m)", label="Scene model")
                metric_batch_model = gr.Dropdown(METRIC_ENCODERS, value=METRIC_ENCODERS[0], label="Metric model scale")
                metric_batch_size = gr.Slider(224, 840, value=518, step=14, label="Inference size")
            metric_batch_submit = gr.Button("Process metric-depth batch", variant="primary")
            metric_batch_output = gr.File(label="Metric depth ZIP")
            metric_batch_submit.click(
                lambda files, model, dataset, size, progress=gr.Progress(): run_image_batch(
                    files, model, size, "metric", DATASET_FOR_LABEL[dataset], progress
                ),
                [metric_batch_files, metric_batch_model, metric_batch_dataset, metric_batch_size],
                [metric_batch_output],
            )

    with gr.Tab("DA-2K evaluation"):
        gr.Markdown(
            "Evaluate relative-depth predictions against the repo’s pairwise annotations. "
            "Upload the official DA-2K ZIP with `annotations.json` and its images."
        )
        da2k_archive = gr.File(label="DA-2K dataset ZIP", type="filepath", file_types=[".zip"])
        with gr.Row():
            da2k_model = gr.Dropdown(RELATIVE_CHOICES, value=RELATIVE_CHOICES[0], label="Relative-depth model")
            da2k_size = gr.Slider(224, 840, value=518, step=14, label="Inference size")
        da2k_submit = gr.Button("Evaluate benchmark", variant="primary")
        da2k_status = gr.Markdown()
        da2k_table = gr.Dataframe(headers=["Scene", "Correct pairs", "Total pairs", "Accuracy (%)"], datatype=["str", "number", "number", "number"], interactive=False)
        da2k_csv = gr.File(label="Benchmark results CSV")
        da2k_submit.click(evaluate_da2k, [da2k_archive, da2k_model, da2k_size], [da2k_status, da2k_table, da2k_csv])

    with gr.Tab("Metric fine-tuning"):
        gr.Markdown(
            "Fine-tune the metric-depth model using the repo’s training loop. Prepare Hypersim or Virtual KITTI 2 first, "
            "then upload split-list text files containing one absolute `image_path depth_path` pair per line. "
            "The stock dataset files point to the original authors’ machines, so they won’t work here unchanged. "
            "This launcher uses one CUDA GPU; training may exceed the memory on a 4 GB card."
        )
        with gr.Row():
            training_dataset = gr.Dropdown(list(DATASET_FOR_LABEL), value="Indoor · Hypersim (up to 20 m)", label="Training dataset")
            training_encoder = gr.Dropdown(METRIC_ENCODERS, value=METRIC_ENCODERS[0], label="Encoder")
        with gr.Row():
            training_list = gr.File(label="Training split list", type="filepath", file_types=[".txt"])
            validation_list = gr.File(label="Validation split list", type="filepath", file_types=[".txt"])
        with gr.Row():
            training_epochs = gr.Number(value=40, label="Epochs", precision=0, minimum=1)
            training_batch_size = gr.Number(value=1, label="Batch size", precision=0, minimum=1)
            training_image_size = gr.Number(value=392, label="Image size", precision=0, minimum=224)
            training_lr = gr.Number(value=0.000005, label="Learning rate", minimum=0.0000001)
        training_output = gr.Textbox(value="metric_depth/exp/gui_run", label="Output folder")
        training_start = gr.Button("Start metric fine-tuning", variant="primary")
        training_status = gr.Markdown()
        training_log_path = gr.State(value=None)
        training_refresh = gr.Button("Refresh training log")
        training_log = gr.Textbox(label="Latest training log", lines=12, interactive=False)
        training_start.click(
            launch_metric_training,
            [training_list, validation_list, training_dataset, training_encoder, training_epochs, training_batch_size, training_image_size, training_lr, training_output],
            [training_status, training_log_path],
        )
        training_refresh.click(read_training_log, [training_log_path], [training_log])


if __name__ == "__main__":
    demo.queue().launch(
        theme=gr.themes.Soft(primary_hue="indigo", neutral_hue="slate"),
        css=CSS,
        inbrowser=True,
    )
