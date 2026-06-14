# 必须在导入 tensorflow 之前设置环境变量
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['PYTHONIOENCODING'] = 'utf-8'

import io
import copy
import json
import random
import socket
import struct
import sys
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tkinter import BOTH, END, LEFT, RIGHT, X, Button, Entry, Frame, Label, LabelFrame, StringVar, Tk, filedialog, \
    messagebox, scrolledtext
from tkinter import ttk

# 设置 Windows 控制台 UTF-8 编码
if sys.platform == 'win32':
    import codecs
    import locale

    # 尝试设置控制台代码页
    try:
        import ctypes

        ctypes.windll.kernel32.SetConsoleCP(65001)
        ctypes.windll.kernel32.SetConsoleOutputCP(65001)
    except:
        pass
    # 包装 stdout/stderr
    try:
        sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'replace')
        sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'replace')
    except:
        pass

import cv2
import numpy as np
from PIL import Image

try:
    import torch
    import torch.nn as nn
    import torchvision.transforms as transforms
except ImportError:
    torch = None
    nn = None
    transforms = None

try:
    import tensorflow as tf
    from tensorflow import keras

    # 完全禁用 TensorFlow 日志输出
    tf.get_logger().setLevel('FATAL')
    # 禁用 absl 日志
    import logging

    logging.getLogger('tensorflow').setLevel(logging.FATAL)
except ImportError:
    tf = None
    keras = None

ROOT = Path(__file__).resolve().parent
TEMP_DIR = ROOT / "TEMP"
IMG_SAVE = ROOT / "IMG_SAVE"
TRAIN_DIR = ROOT / "TRAIN"
TRAIN_RESULT = ROOT / "Train_Result"
MODEL_DIR = ROOT / "Train_Result"
MODEL_PATH = MODEL_DIR / "latest_model.pth"
TFLITE_PATH = MODEL_DIR / "cloud_track_mobilenetv2.tflite"
CAPTURE_PATH = Path("/tmp/pi_capture.jpg")
LABELS = ["alpha", "beta", "mu"]
NUM_CLASSES = len(LABELS)
CLASS_NAMES = LABELS
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def grayscale_to_rgb_tensor(t):
    return tf.repeat(t, repeats=3, axis=-1)


DEFAULT_PI_HOST = "192.168.43.109"
DEFAULT_ESP32_HOST = "192.168.43.7"
HTTP_HOST = "0.0.0.0"
HTTP_PORT = 9000
MODEL_PORT = 5000
INFER_PORT = 8080
PC_IMAGE_PORT = 8888
PC_HOST = "192.168.43.17"
ESP32_PORT = 8000
ESP32_BATCH_COUNTER = 0


class SELayer(nn.Module if nn else object):
    def __init__(self, channel, reduction=16):
        if nn is None:
            return
        super().__init__()
        hidden = max(1, channel // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class ParticleCNN(nn.Module if nn else object):
    def __init__(self, num_classes=3):
        if nn is None:
            return
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.se1 = SELayer(32)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.se2 = SELayer(64)
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.se3 = SELayer(128)
        self.avgpool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.pool1(self.se1(nn.functional.relu(self.bn1(self.conv1(x)), inplace=True)))
        x = self.pool2(self.se2(nn.functional.relu(self.bn2(self.conv2(x)), inplace=True)))
        x = self.se3(nn.functional.relu(self.bn3(self.conv3(x)), inplace=True))
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

    def generate_heatmap(self, x, class_idx=None):
        """生成Grad-CAM热力图"""
        self.eval()
        x = x.requires_grad_(True)

        # 前向传播获取特征图和输出
        features = []

        def hook_fn(module, input, output):
            features.append(output)

        # 注册钩子到最后一层卷积
        handle = self.conv3.register_forward_hook(hook_fn)

        # 前向传播
        output = self.forward(x)

        # 如果没有指定类别，使用预测类别
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        # 反向传播
        self.zero_grad()
        output[0, class_idx].backward()

        # 获取特征图和梯度
        feature_map = features[0]  # [1, 128, H, W]
        grads = feature_map.grad  # [1, 128, H, W]

        # 计算Grad-CAM
        weights = grads.mean(dim=(2, 3), keepdim=True)  # [1, 128, 1, 1]
        cam = (weights * feature_map).sum(dim=1, keepdim=True)  # [1, 1, H, W]
        cam = nn.functional.relu(cam)

        # 归一化
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        # 上采样到输入尺寸
        cam = nn.functional.interpolate(cam, size=(96, 96), mode='bilinear', align_corners=False)

        handle.remove()
        self.zero_grad()

        return cam.squeeze().detach().cpu().numpy(), class_idx


class ParticleMobileNet(nn.Module if nn else object):
    """轻量级MobileNetV2 - 针对96x96小图像优化"""

    def __init__(self, num_classes=3, dropout=0.3, width_mult=0.5):
        if nn is None:
            return
        super().__init__()
        from torchvision import models
        # 使用宽度乘数创建更小的模型
        self.model = models.mobilenet_v2(weights=None, width_mult=width_mult)
        # 单通道输入
        self.model.features[0][0] = nn.Conv2d(1, int(32 * width_mult), kernel_size=3, stride=2, padding=1, bias=False)
        # 移除SE层减少参数量
        # 简化分类器：1280*width_mult -> 256 -> num_classes
        feature_dim = int(1280 * width_mult)
        self.model.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(256, num_classes),
        )
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.model.features(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        return self.model.classifier(x)


class FocalLoss(nn.Module if nn else object):
    def __init__(self, alpha=None, gamma=1.12, reduction="mean", label_smoothing=0.02):
        if nn is None:
            return
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.label_smoothing = label_smoothing
        # 注册 alpha 为 buffer，使其随模型设备自动转移
        if alpha is not None:
            self.register_buffer('alpha', alpha)
        else:
            self.alpha = None

    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction="none", label_smoothing=self.label_smoothing)
        pt = torch.exp(-ce_loss)
        loss = (1 - pt) ** self.gamma * ce_loss
        if self.alpha is not None:
            # alpha 已在初始化时注册为 buffer，会自动跟随模型设备
            loss = self.alpha[targets] * loss
        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "none":
            return loss
        return loss.mean()


class ModelHolder:
    def __init__(self):
        self.lock = threading.Lock()
        self.model = None
        self.device = torch.device("cpu") if torch is not None else None
        self.transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((96, 96)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]) if transforms is not None else None

    def load(self, path):
        if torch is None:
            raise RuntimeError("PyTorch is not installed")
        model_data = torch.load(path, map_location=self.device)
        if isinstance(model_data, nn.Module):
            model = model_data
        else:
            # 优先使用 ParticleMobileNet（与训练一致）
            arch = model_data.get("architecture", "ParticleMobileNet_SE") if isinstance(model_data,
                                                                                        dict) else "ParticleMobileNet_SE"
            if "MobileNet" in arch:
                model = ParticleMobileNet(num_classes=len(LABELS))
            else:
                model = ParticleCNN(num_classes=len(LABELS))
            if isinstance(model_data, dict):
                state_dict = model_data.get("model_state_dict", model_data.get("state_dict", model_data))
            else:
                state_dict = model_data
            model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        with self.lock:
            self.model = model

    def try_load_default(self):
        if MODEL_PATH.exists():
            self.load(MODEL_PATH)

    def predict(self, image_bytes):
        if torch is None or self.transform is None:
            return self.rule_based_predict(image_bytes)
        with self.lock:
            model = self.model
        if model is None:
            return self.rule_based_predict(image_bytes)
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        x = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = model(x)
            prob = torch.softmax(logits, dim=1)[0].cpu().numpy()
        idx = int(np.argmax(prob))
        return {"ok": True, "label": LABELS[idx], "confidence": float(prob[idx]), "scores": prob.tolist(),
                "backend": "pytorch"}

    def rule_based_predict(self, image_bytes):
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return {"ok": False, "error": "failed to decode image"}
        img = cv2.resize(img, (96, 96), interpolation=cv2.INTER_AREA)
        binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return {"ok": True, "label": "beta", "confidence": 0.6, "scores": [0.2, 0.6, 0.2], "backend": "rule"}
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        x, y, w, h = cv2.boundingRect(cnt)
        length = max(w, h)
        thickness = area / max(length, 1)
        if length > 60 and thickness < 5:
            return {"ok": True, "label": "mu", "confidence": 0.75, "scores": [0.1, 0.15, 0.75], "backend": "rule"}
        if 12 <= length <= 65 and thickness >= 3:
            return {"ok": True, "label": "alpha", "confidence": 0.75, "scores": [0.75, 0.15, 0.1], "backend": "rule"}
        return {"ok": True, "label": "beta", "confidence": 0.6, "scores": [0.2, 0.6, 0.2], "backend": "rule"}


model_holder = ModelHolder()


def recvall(conn, n):
    data = bytearray()
    while len(data) < n:
        part = conn.recv(n - len(data))
        if not part:
            raise ConnectionError("socket closed")
        data.extend(part)
    return bytes(data)


def receive_packet(conn):
    head = recvall(conn, 8)
    meta_len, payload_len = struct.unpack(">II", head)
    meta = json.loads(recvall(conn, meta_len).decode("utf-8"))
    payload = recvall(conn, payload_len)
    return meta, payload


def send_packet(conn, meta, payload=b""):
    header = json.dumps(meta, ensure_ascii=False).encode("utf-8")
    conn.sendall(struct.pack(">II", len(header), len(payload)))
    conn.sendall(header)
    conn.sendall(payload)


def ensure_dirs():
    TEMP_DIR.mkdir(exist_ok=True)
    IMG_SAVE.mkdir(exist_ok=True)
    TRAIN_DIR.mkdir(exist_ok=True)
    TRAIN_RESULT.mkdir(exist_ok=True)


def image_files(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def label_from_filename(path):
    name = Path(path).stem.lower()
    for idx, label in enumerate(CLASS_NAMES):
        if name == label or name.startswith(label + "_") or name.startswith(label + "-"):
            return idx
    return None


def send_image(host, port, path, source, extra_meta=None):
    try:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    except Exception as e:
        raise RuntimeError(f"cv2.imread 异常: {path}, 错误: {e}")
    if img is None:
        try:
            from PIL import Image as PILImage
            pil_img = PILImage.open(path)
            if pil_img.mode == 'L':
                img = np.array(pil_img)
            else:
                img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2GRAY)
        except Exception as e:
            raise RuntimeError(f"无法读取图片: {path}, cv2和PIL都失败: {e}")
    img = cv2.resize(img, (96, 96), interpolation=cv2.INTER_LINEAR)
    height, width = img.shape
    payload = img.tobytes()
    meta = {"source": source, "filename": Path(path).name, "format": "raw", "width": width, "height": height,
            "size": len(payload)}
    # 合并额外元数据
    if extra_meta:
        meta.update(extra_meta)
    with socket.create_connection((host, port), timeout=180) as sock:
        send_packet(sock, meta, payload)
        return receive_packet(sock)


def pi_get_json(pi_host, path):
    with urllib.request.urlopen(f"http://{pi_host}:{HTTP_PORT}{path}", timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def receive_pi_image_once(log):
    ensure_dirs()
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", PC_IMAGE_PORT))
    server.listen(1)
    server.settimeout(60)
    log(f"电脑正在监听 {PC_IMAGE_PORT}，等待树莓派发送照片...")
    try:
        conn, _ = server.accept()
        with conn:
            meta, payload = receive_packet(conn)
            filename = meta.get("filename", f"pi_capture_{int(time.time())}.jpg")
            path = TEMP_DIR / filename
            path.write_bytes(payload)
            log(f"收到树莓派照片：{path}")
            return path
    finally:
        server.close()


def receive_pi_images(count, log):
    ensure_dirs()
    for f in TEMP_DIR.glob("*.jpg"):
        f.unlink()

    received = []
    received_lock = threading.Lock()
    counter = [0]

    def handle_connection(conn, addr):
        try:
            with conn:
                meta, payload = receive_packet(conn)
                with received_lock:
                    counter[0] += 1
                    idx = counter[0]
                filename = f"{idx}.jpg"
                path = TEMP_DIR / filename
                path.write_bytes(payload)
                with received_lock:
                    received.append(path)
                log(f"收到树莓派照片 {idx}/{count}：{path}")
        except Exception as e:
            log(f"接收错误: {e}")

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", PC_IMAGE_PORT))
    server.listen(5)
    server.settimeout(max(60, count * 15))

    log(f"电脑正在监听 {PC_IMAGE_PORT}，等待树莓派发送 {count} 张照片...")
    threads = []

    try:
        for _ in range(count):
            try:
                conn, addr = server.accept()
                t = threading.Thread(target=handle_connection, args=(conn, addr))
                t.start()
                threads.append(t)
            except socket.timeout:
                log("等待连接超时")
                break

        # 等待所有线程完成
        for t in threads:
            t.join(timeout=10)

        time.sleep(0.5)
        return received
    finally:
        server.close()


def process_temp_with_esp32(esp32_host, log):
    global ESP32_BATCH_COUNTER
    files = image_files(TEMP_DIR)
    if not files:
        log("TEMP 中没有待处理图片")
        return
    ESP32_BATCH_COUNTER += 1
    batch_id = ESP32_BATCH_COUNTER
    ensure_dirs()
    log(f"IMG_SAVE 目录: {IMG_SAVE}, 存在: {IMG_SAVE.exists()}")
    for idx, path in enumerate(files, 1):
        log(f"正在处理 {idx}/{len(files)}：{path.name} (大小: {path.stat().st_size} 字节)")
        if path.stat().st_size == 0:
            raise RuntimeError(f"文件为空: {path}")
        meta, payload = send_image(esp32_host, ESP32_PORT, path, "pc-temp")
        if meta.get("error"):
            raise RuntimeError(meta["error"])
        width = meta.get("width", 0)
        height = meta.get("height", 0)
        steps = meta.get("steps", 1)
        if width == 0 or height == 0:
            raise RuntimeError("ESP32 返回的图片尺寸无效")
        step_size = width * height
        log(f"图片尺寸: {width}x{height}, 步骤数: {steps}, 总数据大小: {len(payload)} 字节")
        for step in range(steps):
            offset = step * step_size
            step_data = payload[offset:offset + step_size]
            img = np.frombuffer(step_data, dtype=np.uint8).reshape((height, width))
            if img is None:
                raise RuntimeError(f"ESP32 返回的第 {step + 1} 步图片无法解码")
            out_name = f"{idx}_{step + 1}.bmp"
            out = IMG_SAVE / out_name
            log(f"准备保存: {out}, 图像形状: {img.shape}, 数据类型: {img.dtype}")
            try:
                # 确保目录存在
                IMG_SAVE.mkdir(parents=True, exist_ok=True)
                # 转换为3通道BGR格式（cv2.imwrite需要）
                if len(img.shape) == 2:
                    img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                else:
                    img_bgr = img
                out_path = str(out.resolve())
                log(f"尝试保存到: {out_path}")
                success = cv2.imwrite(out_path, img_bgr)
                if not success:
                    # 尝试用PIL作为备选
                    from PIL import Image as PILImage
                    pil_img = PILImage.fromarray(img, mode='L')
                    pil_img.save(out_path)
                    log(f"使用PIL保存成功: {out.name}")
                else:
                    log(f"ESP32 处理步骤 {step + 1}/{steps}：{out.name}")
            except Exception as e:
                import traceback
                log(f"保存错误详情: {traceback.format_exc()}")
                raise RuntimeError(f"保存图片失败: {out}, 错误: {e}")
        log(f"ESP32 处理完成：{path.name} -> {steps} 个步骤")
    log(f"批次 {batch_id} 全部处理完成，共 {len(files)} 张")


def generate_local_heatmaps_from_processed(log):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = [p for p in image_files(IMG_SAVE) if p.name.endswith("_6.bmp")]
    if not files:
        return None
    log(f"准备批量生成 Grad-CAM 热力图，共 {len(files)} 张")
    heat_dir = ROOT / "heat"
    heat_dir.mkdir(parents=True, exist_ok=True)

    if tf is None or keras is None:
        log("TensorFlow/Keras 未安装，无法生成 Grad-CAM 热力图")
        return None

    keras_model_path = TRAIN_RESULT / "best_model.keras"
    if not keras_model_path.exists():
        keras_model_path = TRAIN_RESULT / "final_model.keras"
    if not keras_model_path.exists():
        log(f"未找到 Keras 模型，无法生成 Grad-CAM 热力图: {keras_model_path}")
        return None

    try:
        try:
            model = keras.models.load_model(
                str(keras_model_path),
                compile=False,
                safe_mode=False,
                custom_objects={"grayscale_to_rgb_tensor": grayscale_to_rgb_tensor}
            )
        except TypeError:
            model = keras.models.load_model(
                str(keras_model_path),
                compile=False,
                custom_objects={"grayscale_to_rgb_tensor": grayscale_to_rgb_tensor}
            )
    except Exception as e:
        log(f"加载 Keras 模型失败: {e}")
        return None
    log(f"Grad-CAM 使用模型: {keras_model_path.name}")

    # 找到最后一个卷积层用于 Grad-CAM
    base_model = None
    base_model_index = None
    last_conv_layer = None
    for layer_index, layer in enumerate(model.layers):
        if hasattr(layer, 'layers') and any(isinstance(sub_layer, keras.layers.Conv2D) for sub_layer in layer.layers):
            base_model = layer
            base_model_index = layer_index
    for layer in reversed(model.layers):
        if isinstance(layer, keras.layers.Conv2D):
            last_conv_layer = layer
            break
        # MobileNetV2 是嵌套子模型
        if hasattr(layer, 'layers'):
            for sub_layer in reversed(layer.layers):
                if isinstance(sub_layer, keras.layers.Conv2D):
                    last_conv_layer = sub_layer
                    break
            if last_conv_layer is not None:
                break
    if last_conv_layer is None:
        log("未找到卷积层，无法生成 Grad-CAM")
        return None
    log(f"Grad-CAM 使用卷积层: {last_conv_layer.name}")

    if base_model is None or last_conv_layer not in base_model.layers:
        log("Grad-CAM 需要 MobileNetV2 子模型，当前模型结构不支持")
        return None
    try:
        base_grad_model = keras.models.Model(base_model.inputs, [last_conv_layer.output, base_model.output])
        classifier_layers = model.layers[base_model_index + 1:]
    except Exception as e:
        log(f"构建 Grad-CAM 模型失败: {e}")
        return None

    last_heatmap = None
    for path in files:
        try:
            idx = path.stem.split("_")[0]
            heatmap_path = heat_dir / f"{idx}_heatmap.jpg"
            if heatmap_path.exists():
                heatmap_path.unlink()
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                img = np.array(Image.open(path).convert("L"))
            img = cv2.resize(img, (96, 96), interpolation=cv2.INTER_LINEAR)

            # 模型输入预处理：与训练保持一致 [-1, 1]
            input_arr = (img.astype(np.float32) / 255.0 - 0.5) / 0.5
            input_arr = input_arr.reshape(1, 96, 96, 1)
            input_tensor = tf.convert_to_tensor(input_arr)

            with tf.GradientTape() as tape:
                rgb_tensor = tf.repeat(input_tensor, repeats=3, axis=-1)
                conv_outputs, x = base_grad_model(rgb_tensor, training=False)
                for classifier_layer in classifier_layers:
                    try:
                        x = classifier_layer(x, training=False)
                    except TypeError:
                        x = classifier_layer(x)
                predictions = x
                pred_index = int(tf.argmax(predictions[0]))
                class_channel = predictions[:, pred_index]

            grads = tape.gradient(class_channel, conv_outputs)
            if grads is None:
                raise RuntimeError("梯度为空，Grad-CAM 计算图未连接")
            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
            conv_outputs = conv_outputs[0]
            heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
            heatmap = tf.squeeze(heatmap).numpy()
            heatmap = np.maximum(heatmap, 0)
            if heatmap.max() > 0:
                heatmap = heatmap / heatmap.max()
            heatmap_resized = cv2.resize(heatmap, (96, 96), interpolation=cv2.INTER_LINEAR)
            track_weight = img.astype(np.float32) / 255.0
            track_weight = cv2.GaussianBlur(track_weight, (0, 0), sigmaX=2.0, sigmaY=2.0)
            if track_weight.max() > 0:
                track_weight = track_weight / track_weight.max()
            heatmap_resized = heatmap_resized * track_weight
            if heatmap_resized.max() > 0:
                heatmap_resized = heatmap_resized / heatmap_resized.max()
            heatmap_uint8 = np.uint8(heatmap_resized * 255)

            class_name = CLASS_NAMES[pred_index] if pred_index < len(CLASS_NAMES) else str(pred_index)
            fig, ax = plt.subplots(figsize=(5.8, 4.6), dpi=120)
            im = ax.imshow(heatmap_uint8, cmap="viridis", vmin=0, vmax=255, interpolation="nearest", aspect="equal")
            track_mask = np.ma.masked_where(img < 30, np.full_like(img, 255))
            ax.imshow(track_mask, cmap="gray", vmin=0, vmax=255, alpha=0.75, interpolation="nearest", aspect="equal")
            ax.set_title(f"Grad-CAM: {class_name}", fontsize=12)
            ax.axis("off")
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.08)
            cbar.set_label("Importance", rotation=270, labelpad=18)
            fig.savefig(heatmap_path, bbox_inches="tight", pad_inches=0.15)
            plt.close(fig)
            if not heatmap_path.exists():
                raise RuntimeError(f"热力图保存失败: {heatmap_path}")
            log(f"{path.name} Grad-CAM 已生成: {heatmap_path.resolve()}, class={class_name}")
            last_heatmap = heatmap_path
        except Exception as e:
            log(f"热力图生成失败 {path.name}: {e}")
    return last_heatmap


def send_processed_to_pi(pi_host, log, show_heatmap_callback=None, generate_heatmap=False):
    """批量推理：一次性发送所有图片，直接生成热力图"""
    files = image_files(IMG_SAVE)
    if not files:
        log("IMG_SAVE 中没有待处理图片")
        return None

    # 筛选需要处理的文件
    target_files = [p for p in files if p.name.endswith("_6.bmp")]
    if not target_files:
        log("IMG_SAVE 中没有找到 _6.bmp 结尾的处理图片")
        return None

    log(f"批量推理开始：共 {len(target_files)} 张图片...")
    last_heatmap = None

    # 遍历处理每张图片（一次性推理+热力图）
    for path in target_files:
        try:
            extra_meta = {"generate_heatmap": generate_heatmap}
            meta, payload = send_image(pi_host, INFER_PORT, path, "pc-img-save", extra_meta)

            if meta.get("ok") and payload:
                result = json.loads(payload.decode("utf-8"))
                if "class" in result:
                    class_name = result["class"]
                    confidence = result.get("confidence", 0)
                    idx = path.stem.split("_")[0]
                    log(f"图片{idx}: {class_name}粒子，置信度：{confidence:.2%}")

                    if not generate_heatmap:
                        continue
                    try:
                        heatmap_path = generate_local_heatmaps_from_processed(log)
                        if heatmap_path is None:
                            continue
                        log(f"  热力图已保存: {heatmap_path.name} (Grad-CAM)")
                        last_heatmap = heatmap_path
                        if show_heatmap_callback:
                            show_heatmap_callback(heatmap_path)
                    except Exception as e:
                        log(f"  热力图处理失败: {e}")

                elif result.get("error"):
                    log(f"{path.name}: 推理失败 - {result['error']}")
                else:
                    log(f"{path.name}: 推理结果格式错误")
            elif meta.get("error"):
                log(f"{path.name}: 推理失败 - {meta['error']}")
            else:
                log(f"{path.name}: 推理结果未知")
        except Exception as e:
            log(f"{path.name}: 推理异常 - {e}")

    log(f"批量推理完成：共处理 {len(target_files)} 张图片")
    return last_heatmap


def send_single_image_to_pi(pi_host, image_path, log, show_heatmap_callback=None, generate_heatmap=False):
    """发送单张图片到树莓派进行推理"""
    path = Path(image_path)
    if not path.exists():
        log(f"图片不存在: {image_path}")
        return None

    try:
        extra_meta = {"generate_heatmap": generate_heatmap}
        meta, payload = send_image(pi_host, INFER_PORT, path, "pc-img-save", extra_meta)

        if meta.get("ok") and payload:
            result = json.loads(payload.decode("utf-8"))
            if "class" in result:
                class_name = result["class"]
                confidence = result.get("confidence", 0)
                idx = path.stem.split("_")[0]
                log(f"图片{idx}: {class_name}粒子，置信度：{confidence:.2%}")

                heatmap_path = None
                if generate_heatmap:
                    try:
                        heatmap_path = generate_local_heatmaps_from_processed(log)
                        if heatmap_path is not None:
                            log(f"  热力图已保存: {heatmap_path.name} (Grad-CAM)")
                        if show_heatmap_callback:
                            show_heatmap_callback(heatmap_path)
                    except Exception as e:
                        log(f"  热力图处理失败: {e}")

                return {"class": class_name, "confidence": confidence, "heatmap_path": heatmap_path}
            elif result.get("error"):
                log(f"{path.name}: 推理失败 - {result['error']}")
            else:
                log(f"{path.name}: 推理结果格式错误")
        elif meta.get("error"):
            log(f"{path.name}: 推理失败 - {meta['error']}")
        else:
            log(f"{path.name}: 推理结果未知")
    except Exception as e:
        log(f"{path.name}: 推理异常 - {e}")
    return None


def upload_model_to_pi(pi_host, log):
    # 使用 TFLite 模型文件
    if not TFLITE_PATH.exists():
        raise FileNotFoundError(f"TFLite 模型不存在：{TFLITE_PATH}，请先训练模型")
    payload = TFLITE_PATH.read_bytes()
    total_size = len(payload)
    meta = {"filename": TFLITE_PATH.name, "type": "tflite_model", "size": total_size}
    log(f"正在上传 TFLite 模型: {TFLITE_PATH.name} ({total_size / 1024 / 1024:.2f} MB)...")
    # 增加超时到300秒，给大模型足够时间
    with socket.create_connection((pi_host, MODEL_PORT), timeout=300) as sock:
        sock.settimeout(300)
        send_packet(sock, meta, payload)
        resp, _ = receive_packet(sock)
    log(json.dumps(resp, ensure_ascii=False))


def train_keras_model(log):
    """使用 TensorFlow/Keras 训练 MobileNetV2 并转换为 TFLite"""
    if tf is None or keras is None:
        raise RuntimeError("请先安装 TensorFlow: pip install tensorflow")

    import numpy as np
    from PIL import Image
    import hashlib

    ensure_dirs()
    log("开始准备训练数据 (TensorFlow/Keras)...")
    log("训练后端：TensorFlow/Keras，导出格式：TensorFlow Lite")

    # 准备数据
    samples = [(p, label_from_filename(p)) for p in image_files(TRAIN_DIR) if label_from_filename(p) is not None]
    if not samples:
        raise RuntimeError("TRAIN 中没有找到 alpha_、beta_、mu_ 开头的训练图片")

    counts = {name: sum(1 for _, l in samples if CLASS_NAMES[l] == name) for name in CLASS_NAMES}
    log("训练集统计：" + json.dumps(counts, ensure_ascii=False))

    def split_group_strict(group):
        n = len(group)
        train_end = max(1, int(n * 0.8))
        val_end = min(n, train_end + max(1, int(n * 0.1)))
        return group[:train_end], group[train_end:val_end], group[val_end:]

    train_samples = []
    val_samples = []
    test_samples = []
    for label in range(len(CLASS_NAMES)):
        group = [s for s in samples if s[1] == label]
        group = sorted(group, key=lambda s: str(s[0]).lower())
        train_group, val_group, test_group = split_group_strict(group)
        train_samples.extend(train_group)
        val_samples.extend(val_group)
        test_samples.extend(test_group)
        label_name = CLASS_NAMES[label]
        train_preview = f"{Path(train_group[0][0]).name} ... {Path(train_group[-1][0]).name}" if train_group else "空"
        val_preview = f"{Path(val_group[0][0]).name} ... {Path(val_group[-1][0]).name}" if val_group else "空"
        test_preview = f"{Path(test_group[0][0]).name} ... {Path(test_group[-1][0]).name}" if test_group else "空"
        log(f"{label_name} 连续留出预览：train[{train_preview}], val[{val_preview}], test[{test_preview}]")

    log(f"训练/验证/测试划分：train={len(train_samples)}, val={len(val_samples)}, test={len(test_samples)}")

    if len(train_samples) < 3:
        raise RuntimeError(f"训练样本太少 ({len(train_samples)} 个)")
    if not val_samples or not test_samples:
        raise RuntimeError("验证集或测试集为空，请增加每类训练图片数量")

    split_map = {"train": train_samples, "val": val_samples, "test": test_samples}
    hash_to_splits = {}
    for split_name, split_samples in split_map.items():
        for path, _ in split_samples:
            file_hash = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            hash_to_splits.setdefault(file_hash, set()).add(split_name)
    duplicate_leak_count = sum(1 for split_names in hash_to_splits.values() if len(split_names) > 1)
    if duplicate_leak_count:
        log(f"警告：发现 {duplicate_leak_count} 个跨训练/验证/测试划分的完全重复图片")
    else:
        log("重复图片检查：未发现跨划分完全重复图片")

    def load_image_pil(path):
        img = Image.open(path).convert('L')
        img = img.resize((96, 96))
        img = np.array(img, dtype=np.float32) / 255.0
        img = (img - 0.5) / 0.5  # 归一化到 [-1, 1]
        img = np.expand_dims(img, axis=-1)
        return img

    train_images = np.array([load_image_pil(p) for p, _ in train_samples])
    train_labels_arr = np.array([l for _, l in train_samples])
    val_images = np.array([load_image_pil(p) for p, _ in val_samples])
    val_labels_arr = np.array([l for _, l in val_samples])
    test_images = np.array([load_image_pil(p) for p, _ in test_samples])
    test_labels_arr = np.array([l for _, l in test_samples])

    log(f"数据形状: train={train_images.shape}, val={val_images.shape}, test={test_images.shape}")

    def log_split_image_stats(split_name, images, labels_arr):
        stats = {}
        raw_images = (images[..., 0] + 1.0) / 2.0
        for idx, label_name in enumerate(CLASS_NAMES):
            cls_images = raw_images[labels_arr == idx]
            if len(cls_images) == 0:
                continue
            stats[label_name] = {
                "n": int(len(cls_images)),
                "mean": round(float(cls_images.mean()), 4),
                "std": round(float(cls_images.std()), 4),
                "bright_ratio": round(float((cls_images > 0.5).mean()), 4)
            }
        log(f"{split_name} 图像统计：" + json.dumps(stats, ensure_ascii=False))

    log_split_image_stats("train", train_images, train_labels_arr)
    log_split_image_stats("val", val_images, val_labels_arr)
    log_split_image_stats("test", test_images, test_labels_arr)

    import io
    import sys
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()

    try:
        tf.get_logger().setLevel('FATAL')

        batch_size = 32

        # ========== 改进1：更强的数据增强 ==========
        # 几何增强放在模型内（作为 Keras 层，仅训练时生效）
        data_augmentation = keras.Sequential([
            keras.layers.RandomFlip("horizontal"),
            keras.layers.RandomFlip("vertical"),  # 新增：上下翻转
            keras.layers.RandomRotation(0.05, fill_mode='nearest'),  # ±18°
            keras.layers.RandomZoom(0.08, 0.08, fill_mode='nearest'),  # ±8% 缩放
            keras.layers.RandomTranslation(0.08, 0.08, fill_mode='nearest'),  # ±8% 平移
        ], name='data_augmentation')

        def augment(img, label):
            # 像素级增强（在 tf.data 中做，效率更高）
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_flip_up_down(img)
            img = tf.image.random_brightness(img, 0.08)  # 从 0.03 提升到 0.08
            img = tf.image.random_contrast(img, 0.85, 1.15)  # 从 0.97~1.03 放宽到 0.85~1.15
            img = tf.clip_by_value(img, -1.0, 1.0)
            return img, label

        def normalize(img, label):
            img = tf.clip_by_value(img, -1.0, 1.0)
            return img, label

        # 训练集：增强 + 重复2轮以增加每 epoch 的多样性
        train_ds = tf.data.Dataset.from_tensor_slices((train_images, train_labels_arr))
        train_ds = train_ds.shuffle(len(train_samples), reshuffle_each_iteration=True)
        train_ds = train_ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
        train_ds = train_ds.repeat(2)  # 每 epoch 过两遍增强后的数据
        train_ds = train_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

        train_eval_ds = tf.data.Dataset.from_tensor_slices((train_images, train_labels_arr))
        train_eval_ds = train_eval_ds.map(normalize, num_parallel_calls=tf.data.AUTOTUNE)
        train_eval_ds = train_eval_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

        val_ds = tf.data.Dataset.from_tensor_slices((val_images, val_labels_arr))
        val_ds = val_ds.map(normalize, num_parallel_calls=tf.data.AUTOTUNE)
        val_ds = val_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

        test_ds = tf.data.Dataset.from_tensor_slices((test_images, test_labels_arr))
        test_ds = test_ds.map(normalize, num_parallel_calls=tf.data.AUTOTUNE)
        test_ds = test_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

        # ========== 改进2：模型结构 —— 更强的正则化 ==========
        log("创建 TensorFlow/Keras MobileNetV2 模型 (96x96输入，优先使用预训练权重)...")
        inputs = keras.layers.Input(shape=(96, 96, 1))
        x = keras.layers.Lambda(grayscale_to_rgb_tensor, output_shape=(96, 96, 3), name='grayscale_to_rgb')(inputs)

        # 在送入 backbone 前做几何增强（仅训练时生效）
        x = data_augmentation(x)

        pretrained_loaded = False
        try:
            base_model = keras.applications.MobileNetV2(
                input_shape=(96, 96, 3),
                include_top=False,
                weights='imagenet',
                alpha=0.5
            )
            pretrained_loaded = True
            log("已加载 ImageNet 预训练权重")
        except Exception as e:
            log(f"预训练权重不可用，回退为从零训练: {e}")
            base_model = keras.applications.MobileNetV2(
                input_shape=(96, 96, 3),
                include_top=False,
                weights=None,
                alpha=0.5
            )
        for layer in base_model.layers:
            if isinstance(layer, keras.layers.BatchNormalization):
                layer.trainable = False
            else:
                layer.trainable = True
        x = base_model(x)
        x = keras.layers.GlobalAveragePooling2D()(x)

        # 正则化强度提升
        x = keras.layers.GaussianNoise(0.02)(x)  # 从 0.01 提升到 0.02
        x = keras.layers.Dropout(0.5)(x)  # 从 0.35 提升到 0.5
        regularizer = keras.regularizers.L1L2(l1=1e-5, l2=5e-4)  # L2 从 1e-4 提升到 5e-4

        x = keras.layers.Dense(128, activation='relu', kernel_regularizer=regularizer)(x)
        x = keras.layers.Dropout(0.35)(x)  # 第二处 dropout 也略增
        outputs = keras.layers.Dense(len(CLASS_NAMES), activation='softmax', kernel_regularizer=regularizer)(x)

        model = keras.Model(inputs=inputs, outputs=outputs)

        # ========== 改进3：学习率与训练策略 ==========
        # 学习率稍微调高一点，配合强正则化，让模型有足够动力收敛
        base_learning_rate = 0.0001 if pretrained_loaded else 0.0005
        warmup_epochs = 3  # 从 5 减到 3，减少热身占用
        total_epochs = 100  # 从 60 提升到 100，给足收敛时间
        steps_per_epoch = max(1, int(np.ceil(len(train_samples) * 2 / batch_size)))  # *2 因为 repeat(2)
        warmup_steps = warmup_epochs * steps_per_epoch
        decay_steps = max(1, (total_epochs - warmup_epochs) * steps_per_epoch)

        class WarmupCosineDecay(keras.optimizers.schedules.LearningRateSchedule):
            def __init__(self, initial_learning_rate, warmup_steps, decay_steps, alpha=0.1):  # alpha 从 0.2 降到 0.1，衰减更慢
                super().__init__()
                self.initial_learning_rate = initial_learning_rate
                self.warmup_steps = warmup_steps
                self.decay_steps = decay_steps
                self.alpha = alpha
                self.cosine_decay = keras.optimizers.schedules.CosineDecay(
                    initial_learning_rate=initial_learning_rate,
                    decay_steps=decay_steps,
                    alpha=alpha
                )

            def __call__(self, step):
                step = tf.cast(step, tf.float32)
                warmup_lr = self.initial_learning_rate * (step + 1.0) / max(1, self.warmup_steps)
                cosine_lr = self.cosine_decay(tf.maximum(step - self.warmup_steps, 0.0))
                return tf.where(step < self.warmup_steps, warmup_lr, cosine_lr)

            def get_config(self):
                return {
                    "initial_learning_rate": self.initial_learning_rate,
                    "warmup_steps": self.warmup_steps,
                    "decay_steps": self.decay_steps,
                    "alpha": self.alpha
                }

        learning_rate = WarmupCosineDecay(base_learning_rate, warmup_steps, decay_steps, alpha=0.1)
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0)

        # ========== 改进4：标签平滑 ==========
        # ========== 改进4：标签平滑 ==========
        def make_loss_fn(num_classes, smoothing=0.05):
            def loss(y_true, y_pred):
                y_true_one_hot = tf.one_hot(tf.cast(y_true, tf.int32), num_classes)
                y_true_smooth = y_true_one_hot * (1.0 - smoothing) + smoothing / num_classes
                return tf.keras.losses.categorical_crossentropy(y_true_smooth, y_pred)

            return loss

        loss_fn = make_loss_fn(len(CLASS_NAMES), smoothing=0.05)
        model.compile(optimizer=optimizer, loss=loss_fn, metrics=['accuracy'])

        log(f"模型已创建: 输入{model.input_shape} 输出{model.output_shape}")
        log(f"总参数量: {model.count_params():,}")

        class ProgressCallback(keras.callbacks.Callback):
            def __init__(self, log_func):
                super().__init__()
                self.log = log_func

            def on_epoch_end(self, epoch, logs=None):
                if epoch % 5 == 0:
                    logs = logs or {}
                    loss = logs.get('loss', 0)
                    acc = logs.get('accuracy', 0)
                    val_loss = logs.get('val_loss', 0)
                    val_acc = logs.get('val_accuracy', 0)
                    self.log(
                        f"Epoch {epoch}: loss={loss:.4f} acc={acc:.4f} | val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        from sklearn.metrics import f1_score as sk_f1_score
        class F1HistoryCallback(keras.callbacks.Callback):
            def __init__(self):
                super().__init__()
                self.train_f1 = []
                self.val_f1 = []

            def on_epoch_end(self, epoch, logs=None):
                train_pred = np.argmax(self.model.predict(train_eval_ds, verbose=0), axis=1)
                val_pred = np.argmax(self.model.predict(val_ds, verbose=0), axis=1)
                self.train_f1.append(sk_f1_score(train_labels_arr, train_pred, average='macro'))
                self.val_f1.append(sk_f1_score(val_labels_arr, val_pred, average='macro'))

        f1_history_callback = F1HistoryCallback()

        # ========== 改进5：回调策略调整 ==========
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss', mode='min', patience=8,
                restore_best_weights=True, min_delta=0.0005, verbose=0
            ),
            keras.callbacks.ModelCheckpoint(
                str(TRAIN_RESULT / 'best_model.keras'),
                monitor='val_accuracy', mode='max', save_best_only=True, verbose=0
            ),
            ProgressCallback(log),
            f1_history_callback
        ]

        log(f"开始训练 MobileNetV2 ({total_epochs} epochs, batch={batch_size}, Adam lr warmup→{base_learning_rate:g}, patience=12)...")

        sys.stdout = io.StringIO()
        sys.stderr = io.StringIO()

        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=total_epochs,
            validation_freq=1,
            callbacks=callbacks,
            verbose=0
        )

        sys.stdout = old_stdout
        sys.stderr = old_stderr
        log(f"训练完成！共 {len(history.history['loss'])} 轮")
        if history.history.get('val_loss'):
            best_val_loss = min(history.history['val_loss'])
            best_epoch = history.history['val_loss'].index(best_val_loss) + 1
            log(f"最佳验证 Loss: {best_val_loss:.4f} (epoch {best_epoch})")
        if history.history.get('val_accuracy'):
            best_val_acc = max(history.history['val_accuracy'])
            best_epoch_acc = history.history['val_accuracy'].index(best_val_acc) + 1
            log(f"最佳验证准确率: {best_val_acc:.4f} (epoch {best_epoch_acc})")
        history.history['f1'] = f1_history_callback.train_f1[:len(history.history['loss'])]
        history.history['val_f1'] = f1_history_callback.val_f1[:len(history.history['loss'])]

    except UnicodeDecodeError as e:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        log(f"警告：训练时出现编码警告（可忽略）: {e}")
        history = type('obj', (object,),
                       {'history': {'loss': [], 'val_loss': [], 'accuracy': [], 'val_accuracy': []}})()
    except Exception as e:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        log(f"训练过程出错: {e}")
        raise
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr

    TRAIN_RESULT.mkdir(parents=True, exist_ok=True)

    history_dict = history.history
    history_path = TRAIN_RESULT / "training_history.json"
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump(history_dict, f, indent=2, ensure_ascii=False)

    labels_path = TRAIN_RESULT / "labels.txt"
    with open(labels_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(CLASS_NAMES))

    log("转换为 TensorFlow Lite 格式...")
    try:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        tflite_model = converter.convert()
        with open(TFLITE_PATH, 'wb') as f:
            f.write(tflite_model)
        log(f"TFLite 模型已保存: {TFLITE_PATH} ({len(tflite_model) / 1024 / 1024:.2f} MB)")
    except Exception as e:
        log(f"TFLite 转换失败: {e}")
        log("尝试无优化转换...")
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_model = converter.convert()
        with open(TFLITE_PATH, 'wb') as f:
            f.write(tflite_model)
        log(f"TFLite 模型已保存 (无优化): {TFLite_PATH} ({len(tflite_model) / 1024 / 1024:.2f} MB)")

    keras_path = TRAIN_RESULT / 'final_model.keras'
    model.save(str(keras_path))

    log("评估模型...")
    try:
        train_loss, train_acc = model.evaluate(train_eval_ds, verbose=0)
        val_loss, val_acc = model.evaluate(val_ds, verbose=0)
        test_loss, test_acc = model.evaluate(test_ds, verbose=0)
        log(f"训练集准确率: {train_acc:.4f}")
        log(f"验证集准确率: {val_acc:.4f}")
        log(f"测试集准确率: {test_acc:.4f}")
    except Exception as e:
        log(f"评估出错: {e}")

    # 绘制训练曲线
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix, accuracy_score, f1_score, precision_score, recall_score

        if len(history_dict.get('loss', [])) == 0:
            log("无训练历史数据，跳过绘图")
        else:
            epochs = range(1, len(history_dict['loss']) + 1)

            COLOR_TRAIN = '#008080'
            COLOR_VAL = '#B22222'
            COLOR_LR = '#006400'
            COLOR_SCATTER = '#5F9EA0'
            COLOR_IDEAL = '#DC143C'

            val_epochs = list(range(1, len(history_dict['loss']) + 1))
            if len(val_epochs) > len(history_dict.get('val_loss', [])):
                val_epochs = val_epochs[:len(history_dict.get('val_loss', []))]

            fig1, axes1 = plt.subplots(2, 2, figsize=(14, 10))

            axes1[0, 0].plot(epochs, history_dict['loss'], color=COLOR_TRAIN,
                             label='Train Loss', linewidth=1.5)
            if 'val_loss' in history_dict and len(val_epochs) == len(history_dict['val_loss']):
                axes1[0, 0].plot(val_epochs, history_dict['val_loss'], color=COLOR_VAL,
                                 label='Val Loss', linewidth=1.5)
            axes1[0, 0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
            axes1[0, 0].set_xlabel('Epoch', fontsize=12)
            axes1[0, 0].set_ylabel('Loss', fontsize=12)
            axes1[0, 0].legend(loc='upper right', fontsize=10)
            axes1[0, 0].grid(True, linestyle='--', alpha=0.4)

            axes1[0, 1].plot(epochs, history_dict['accuracy'], color=COLOR_TRAIN,
                             label='Train Accuracy', linewidth=1.5)
            if 'val_accuracy' in history_dict and len(val_epochs) == len(history_dict['val_accuracy']):
                axes1[0, 1].plot(val_epochs, history_dict['val_accuracy'], color=COLOR_VAL,
                                 label='Val Accuracy', linewidth=1.5)
            axes1[0, 1].set_title('Accuracy Score Evolution', fontsize=14, fontweight='bold')
            axes1[0, 1].set_xlabel('Epoch', fontsize=12)
            axes1[0, 1].set_ylabel('Accuracy', fontsize=12)
            axes1[0, 1].set_ylim(-0.05, 1.05)
            axes1[0, 1].legend(loc='lower right', fontsize=10)
            axes1[0, 1].grid(True, linestyle='--', alpha=0.4)

            train_f1 = history_dict.get('f1', [])
            val_f1 = history_dict.get('val_f1', [])
            axes1[1, 0].plot(epochs, train_f1, color=COLOR_TRAIN,
                             label='Train F1', linewidth=1.5)
            if len(val_f1) > 0 and len(val_epochs) == len(val_f1):
                axes1[1, 0].plot(val_epochs, val_f1, color=COLOR_VAL,
                                 label='Val F1', linewidth=1.5)
            axes1[1, 0].set_title('F1 Score Evolution', fontsize=14, fontweight='bold')
            axes1[1, 0].set_xlabel('Epoch', fontsize=12)
            axes1[1, 0].set_ylabel('F1 Score', fontsize=12)
            axes1[1, 0].set_ylim(-0.05, 1.05)
            axes1[1, 0].legend(loc='lower right', fontsize=10)
            axes1[1, 0].grid(True, linestyle='--', alpha=0.4)

            lr_epochs = list(range(1, total_epochs + 1))
            lr_history = [float(learning_rate((epoch_idx - 1) * steps_per_epoch).numpy()) for epoch_idx in lr_epochs]

            axes1[1, 1].semilogy(lr_epochs, lr_history, color=COLOR_LR,
                                 label='Learning Rate', linewidth=2)
            if len(epochs) < total_epochs:
                axes1[1, 1].axvline(len(epochs), color='gray', linestyle='--', linewidth=1, alpha=0.6)
            axes1[1, 1].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
            axes1[1, 1].set_xlabel('Epoch', fontsize=12)
            axes1[1, 1].set_ylabel('Learning Rate', fontsize=12)
            axes1[1, 1].legend(loc='upper right', fontsize=10)
            axes1[1, 1].grid(True, linestyle='--', alpha=0.4, which='both')

            fig1.tight_layout(pad=3.0)
            fig1.savefig(TRAIN_RESULT / "Tarin1.png", dpi=150, bbox_inches='tight')
            plt.close(fig1)
            log(f"图1已保存：{TRAIN_RESULT / 'Tarin1.png'}")

            test_pred = model.predict(test_ds, verbose=0)
            test_pred_labels = np.argmax(test_pred, axis=1)
            pred_counts = {
                CLASS_NAMES[i]: int(np.sum(test_pred_labels == i))
                for i in range(len(CLASS_NAMES))
            }
            log("测试集预测分布：" + json.dumps(pred_counts, ensure_ascii=False))

            cm = confusion_matrix(test_labels_arr, test_pred_labels)
            acc = accuracy_score(test_labels_arr, test_pred_labels)
            f1_macro = f1_score(test_labels_arr, test_pred_labels, average='macro')
            f1_weighted = f1_score(test_labels_arr, test_pred_labels, average='weighted')
            precision = precision_score(test_labels_arr, test_pred_labels, average='macro')
            recall = recall_score(test_labels_arr, test_pred_labels, average='macro')
            log("测试集混淆矩阵：" + json.dumps(cm.tolist(), ensure_ascii=False))

            fig2, ax2 = plt.subplots(figsize=(10, 10))

            rng = np.random.default_rng(42)
            jitter = 0.04
            true_jittered = test_labels_arr + rng.normal(0, jitter, size=len(test_labels_arr))
            pred_jittered = test_pred_labels + rng.normal(0, jitter, size=len(test_pred_labels))
            ax2.scatter(true_jittered, pred_jittered,
                        c=COLOR_SCATTER, s=45, alpha=0.75, marker='o',
                        edgecolors='none', label='Correct')

            ax2.plot([-0.5, len(CLASS_NAMES) - 0.5], [-0.5, len(CLASS_NAMES) - 0.5], color=COLOR_IDEAL, linestyle='--',
                     label='Ideal Fit (y=x)', linewidth=2.5)

            ax2.set_xticks(range(len(CLASS_NAMES)))
            ax2.set_yticks(range(len(CLASS_NAMES)))
            tick_labels = [f"{name.capitalize()} ({i})" for i, name in enumerate(CLASS_NAMES)]
            ax2.set_xticklabels(tick_labels, fontsize=11)
            ax2.set_yticklabels(tick_labels, fontsize=11)

            ax2.set_title('Particle Classification: Predicted vs True', fontsize=16, fontweight='bold')
            ax2.set_xlabel('True Label', fontsize=13)
            ax2.set_ylabel('Predicted Label', fontsize=13)
            ax2.legend(loc='lower right', fontsize=11)
            ax2.grid(True, linestyle='-', alpha=0.18)
            ax2.set_xlim(-0.5, len(CLASS_NAMES) - 0.5)
            ax2.set_ylim(-0.5, len(CLASS_NAMES) - 0.5)

            textstr = '\n'.join([
                f'Accuracy     = {acc:.4f}',
                f'F1 (macro)   = {f1_macro:.4f}',
                f'F1 (weighted)= {f1_weighted:.4f}',
                f'Precision    = {precision:.4f}',
                f'Recall       = {recall:.4f}'
            ])
            props = dict(boxstyle='round', facecolor='#F5F5DC', alpha=0.9, edgecolor='gray')
            ax2.text(0.02, 0.88, textstr, transform=ax2.transAxes, fontsize=11,
                     verticalalignment='top', bbox=props, family='monospace')

            fig2.tight_layout()
            fig2.savefig(TRAIN_RESULT / "Tarin2.png", dpi=150, bbox_inches='tight')
            plt.close(fig2)
            log(f"图2已保存：{TRAIN_RESULT / 'Tarin2.png'}")
    except Exception as e:
        log(f"绘图失败: {e}")

    log("训练完成！")
    return model, history_dict


def capture_image():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("camera open failed")
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("camera capture failed")
    if not cv2.imwrite(str(CAPTURE_PATH), frame):
        raise RuntimeError("failed to write captured image")
    return CAPTURE_PATH


def send_image_to_pc(image_path):
    payload = Path(image_path).read_bytes()
    meta = {"type": "capture", "filename": Path(image_path).name, "format": "jpeg", "source": "raspberry-pi"}
    with socket.create_connection((PC_HOST, PC_IMAGE_PORT), timeout=10) as sock:
        send_packet(sock, meta, payload)


class ControlHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print("HTTP", self.address_string(), fmt % args)

    def send_json(self, data, code=200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        try:
            path = self.path.split("?", 1)[0]
            if path == "/status":
                self.send_json({
                    "ok": True,
                    "service": "pi_server",
                    "model_loaded": model_holder.model is not None,
                    "model_path": str(MODEL_PATH),
                    "torch_available": torch is not None,
                    "time": time.time(),
                })
            elif path == "/shoot":
                image_path = capture_image()
                send_image_to_pc(image_path)
                self.send_json({"ok": True, "image": str(image_path), "sent_to": f"{PC_HOST}:{PC_IMAGE_PORT}"})
            else:
                self.send_json({"ok": False, "error": "not found", "path": path}, 404)
        except Exception as exc:
            self.send_json({"ok": False, "error": str(exc)}, 500)


class ThreadedTCPServer:
    def __init__(self, host, port, handler):
        self.host = host
        self.port = port
        self.handler = handler

    def serve_forever(self):
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((self.host, self.port))
        server.listen(5)
        print(f"listening tcp {self.host}:{self.port}")
        while True:
            conn, addr = server.accept()
            threading.Thread(target=self.handler, args=(conn, addr), daemon=True).start()


def handle_model_upload(conn, addr):
    with conn:
        try:
            meta, payload = receive_packet(conn)
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            target = MODEL_PATH
            target.write_bytes(payload)
            model_holder.load(target)
            send_packet(conn, {"ok": True, "model": str(target), "bytes": len(payload)})
        except Exception as exc:
            try:
                send_packet(conn, {"ok": False, "error": str(exc)})
            except Exception:
                pass


def handle_inference(conn, addr):
    with conn:
        try:
            meta, payload = receive_packet(conn)
            result = model_holder.predict(payload)
            result["meta"] = meta
            stem = Path(meta.get("filename", f"frame_{int(time.time() * 1000)}.jpg")).stem
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            (MODEL_DIR / f"{stem}_predict.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                            encoding="utf-8")
            send_packet(conn, result)
        except Exception as exc:
            try:
                send_packet(conn, {"ok": False, "error": str(exc)})
            except Exception:
                pass


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("粒子径迹采集与识别控制台")
        self.root.geometry("1180x760")
        self.pi_host = StringVar(value=DEFAULT_PI_HOST)
        self.esp32_host = StringVar(value=DEFAULT_ESP32_HOST)
        self.status_var = StringVar(value="待机")
        self.esp32_status_var = StringVar(value="ESP32: 未连接")
        self.pi_status_var = StringVar(value="树莓派: 未连接")
        self.buffer_var = StringVar(value="TEMP: 0 | IMG_SAVE: 0")
        self.capture_count_var = StringVar(value="5")
        # 当前选中的推理图片
        self.selected_image_var = StringVar(value="")
        self.current_image_path = None  # 当前选中的图片路径
        self.inferred_images = set()  # 已推理过的图片集合（用于热力图生成检查）
        self.selected_original_idx = None  # 当前选中的原始图索引（用于绑定热力图）
        self.original_files = []  # 原始图文件列表
        # 图片引用保护，防止GC清理
        self._original_photo_ref = None
        self._processed_photo_ref = None
        self._heatmap_photo_ref = None
        self._running = True  # 标记应用是否运行中
        self.build_ui()

        # 注册窗口关闭处理程序
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    def build_ui(self):
        top = Frame(self.root, padx=10, pady=8)
        top.pack(fill=X)
        Label(top, text="状态:", font=("Arial", 10, "bold")).pack(side=LEFT)
        Label(top, textvariable=self.status_var, fg="gray").pack(side=LEFT, padx=6)
        Label(top, textvariable=self.esp32_status_var, fg="red").pack(side=LEFT, padx=18)
        Label(top, textvariable=self.pi_status_var, fg="orange").pack(side=LEFT, padx=18)
        Label(top, textvariable=self.buffer_var, fg="purple").pack(side=LEFT, padx=18)

        config = LabelFrame(self.root, text="当前配置", padx=8, pady=6)
        config.pack(fill=X, padx=10, pady=4)
        Label(config, text="树莓派 IP").pack(side=LEFT)
        Entry(config, textvariable=self.pi_host, width=16).pack(side=LEFT, padx=4)
        Label(config, text=f"HTTP:{HTTP_PORT} 模型:{MODEL_PORT} 推理:{INFER_PORT} 数据:{PC_IMAGE_PORT}").pack(side=LEFT,
                                                                                                              padx=12)
        Label(config, text="ESP32 IP").pack(side=LEFT, padx=(18, 0))
        Entry(config, textvariable=self.esp32_host, width=16).pack(side=LEFT, padx=4)
        Label(config, text=f"端口:{ESP32_PORT}").pack(side=LEFT, padx=6)
        Label(config, text="拍照次数").pack(side=LEFT, padx=(18, 0))
        Entry(config, textvariable=self.capture_count_var, width=6).pack(side=LEFT, padx=4)

        buttons = LabelFrame(self.root, text="控制面板", padx=8, pady=6)
        buttons.pack(fill=X, padx=10, pady=4)
        for text, cmd in [
            ("连接ESP32", self.check_esp32),
            ("连接树莓派", self.check_pi),
            ("批量拍照", self.shoot_with_receive),
            ("训练模型", self.train),
            ("发送模型", self.upload_model),
            ("树莓派推理(选中)", self.infer_selected),
            ("批量推理全部", self.infer_pi),
            ("选择图片加入TEMP", self.add_images),
            ("清除TEMP缓存", self.clear_temp),
            ("清空处理后图片", self.clear_processed),
        ]:
            Button(buttons, text=text, command=cmd).pack(side=LEFT, padx=3, pady=3)

        def safe_startfile(path, name):
            try:
                if path.exists():
                    os.startfile(path)
                else:
                    messagebox.showwarning("提示", f"{name} 目录不存在: {path}")
            except Exception as e:
                messagebox.showerror("错误", f"无法打开 {name}: {e}")

        Button(buttons, text="打开TEMP", command=lambda: safe_startfile(TEMP_DIR, "TEMP")).pack(side=RIGHT, padx=3,
                                                                                                pady=3)
        Button(buttons, text="打开结果", command=lambda: safe_startfile(IMG_SAVE, "IMG_SAVE")).pack(side=RIGHT, padx=3,
                                                                                                    pady=3)
        Button(buttons, text="训练结果", command=lambda: safe_startfile(TRAIN_RESULT, "训练结果")).pack(side=RIGHT,
                                                                                                        padx=3, pady=3)

        # 图片选择器（放在按钮下方，宽度与预览图匹配）
        selector_frame = Frame(self.root)
        selector_frame.pack(fill=X, padx=10, pady=(0, 4))
        Label(selector_frame, text="选择原始图:").pack(side=LEFT)
        self.original_selector = ttk.Combobox(selector_frame, width=18, state="readonly")
        self.original_selector.pack(side=LEFT, padx=4)
        self.original_selector.bind("<<ComboboxSelected>>", self.on_original_selected)
        Button(selector_frame, text="刷新", command=self.refresh_original_list, width=6).pack(side=LEFT)

        display = Frame(self.root, height=280)
        display.pack(fill=X, expand=False, padx=10, pady=4)
        display.pack_propagate(False)

        # 三栏图片显示区域（使用grid比例布局）
        image_panel = Frame(display, height=260)
        image_panel.pack(side=LEFT, fill=BOTH, expand=True)
        image_panel.columnconfigure(0, weight=1)  # 原始图：小
        image_panel.columnconfigure(1, weight=1)  # 处理图：中等
        image_panel.columnconfigure(2, weight=2)  # 热力图：大
        image_panel.rowconfigure(0, weight=1, minsize=240)

        # 左侧：原始图（拍摄）- 缩小
        self.original_frame = LabelFrame(image_panel, text="原始图(拍摄)", padx=5, pady=5)
        self.original_frame.grid(row=0, column=0, sticky="nsew", padx=4)
        self.original_label = Label(self.original_frame, text="[无数据]", bg="black", fg="white", width=18, height=8)
        self.original_label.pack(fill=BOTH, expand=True)

        # 中间：处理后图片（ESP32处理后的）
        self.processed_frame = LabelFrame(image_panel, text="处理后图片(ESP32)", padx=5, pady=5)
        self.processed_frame.grid(row=0, column=1, sticky="nsew", padx=4)
        self.processed_label = Label(self.processed_frame, text="[无数据]", bg="black", fg="white", width=18, height=8)
        self.processed_label.pack(fill=BOTH, expand=True)

        # 右侧：热力图（与原始图绑定）- 放大
        self.heatmap_frame = LabelFrame(image_panel, text="热力图(ESP处理后自动生成)", padx=5, pady=5)
        self.heatmap_frame.grid(row=0, column=2, sticky="nsew", padx=4)
        self.heatmap_label = Label(self.heatmap_frame, text="[无数据]", bg="black", fg="white", width=24, height=10)
        self.heatmap_label.pack(fill=BOTH, expand=True)

        info_frame = LabelFrame(display, text="粒子信息 & 分类结果", padx=6, pady=6)
        info_frame.pack(side=RIGHT, fill=BOTH, padx=4)
        self.info_box = scrolledtext.ScrolledText(info_frame, width=38, height=14)
        self.info_box.pack(fill=BOTH, expand=True)

        log_frame = LabelFrame(self.root, text="系统日志", padx=8, pady=6)
        log_frame.pack(fill=BOTH, expand=True, padx=10, pady=8)
        self.log_box = scrolledtext.ScrolledText(log_frame, height=10, font=("Consolas", 9))
        self.log_box.pack(fill=BOTH, expand=True)
        self.update_buffer_status()

    def log(self, text):
        self.root.after(0, lambda: self._append_log(text))

    def _append_log(self, text):
        try:
            # 确保文本是字符串并处理编码问题
            if isinstance(text, bytes):
                text = text.decode('utf-8', errors='replace')
            else:
                text = str(text)
                # 移除或替换可能导致编码问题的字符
                text = text.encode('utf-8', errors='replace').decode('utf-8')
            self.log_box.insert(END, f"[{time.strftime('%H:%M:%S')}] {text}\n")
            self.log_box.see(END)
        except Exception as e:
            # 如果还是失败，使用安全模式
            safe_text = str(text).encode('ascii', 'replace').decode('ascii')
            self.log_box.insert(END, f"[{time.strftime('%H:%M:%S')}] {safe_text}\n")
            self.log_box.see(END)

    def info(self, text):
        self.root.after(0, lambda: self._append_info(text))

    def _append_info(self, text):
        self.info_box.insert(END, f"[{time.strftime('%H:%M:%S')}] {text}\n")
        self.info_box.see(END)

    def set_status(self, text):
        self.root.after(0, lambda: self.status_var.set(text))

    def set_esp32_status(self, text):
        self.root.after(0, lambda: self.esp32_status_var.set(text))

    def show_original_image(self, path):
        """在左侧窗口显示原始图（保持宽高比）"""
        try:
            from PIL import Image, ImageTk
            img = Image.open(path)
            try:
                resample = Image.Resampling.LANCZOS
            except AttributeError:
                resample = Image.LANCZOS
            # 保持宽高比缩放
            img.thumbnail((280, 210), resample)
            photo = ImageTk.PhotoImage(img)
            self.original_label.config(image=photo, text="")
            self.original_label.image = photo
            self._original_photo_ref = photo
        except Exception as e:
            self.log(f"显示原始图失败: {e}")

    def show_capture_image(self, path):
        """兼容旧方法，调用show_original_image"""
        self.show_original_image(path)

    def show_processed_image(self, path):
        """在中间窗口显示处理后图片（保持宽高比）"""
        try:
            from PIL import Image, ImageTk
            img = Image.open(path)
            try:
                resample = Image.Resampling.LANCZOS
            except AttributeError:
                resample = Image.LANCZOS
            # 保持宽高比缩放
            img.thumbnail((280, 210), resample)
            photo = ImageTk.PhotoImage(img)
            self.processed_label.config(image=photo, text="")
            self.processed_label.image = photo
            self._processed_photo_ref = photo
        except Exception as e:
            self.log(f"显示处理后图片失败: {e}")

    def show_heatmap(self, path):
        """在右侧窗口显示热力图（保持宽高比）"""
        try:
            from PIL import Image, ImageTk
            img = Image.open(path)
            try:
                resample = Image.Resampling.LANCZOS
            except AttributeError:
                resample = Image.LANCZOS
            # 保持宽高比缩放，避免压扁
            img.thumbnail((420, 240), resample)
            photo = ImageTk.PhotoImage(img)
            self.heatmap_label.config(image=photo, text="")
            self.heatmap_label.image = photo
            self._heatmap_photo_ref = photo
        except Exception as e:
            self.log(f"显示热力图失败: {e}")

    def set_pi_status(self, text):
        self.root.after(0, lambda: self.pi_status_var.set(text))

    def update_buffer_status(self):
        temp_count = len(image_files(TEMP_DIR)) if TEMP_DIR.exists() else 0
        img_count = len(image_files(IMG_SAVE)) if IMG_SAVE.exists() else 0
        self.buffer_var.set(f"TEMP: {temp_count} | IMG_SAVE: {img_count}")
        self.root.after(1000, self.update_buffer_status)

    def run_bg(self, func):
        def wrapper():
            try:
                func()
            except Exception as exc:
                if self._running:  # 只在应用运行中时才显示错误
                    self.log(f"错误：{exc}")
                    self.root.after(0, lambda: messagebox.showerror("错误", str(exc)))

        threading.Thread(target=wrapper, daemon=True).start()

    def on_closing(self):
        """窗口关闭处理程序"""
        self._running = False
        self.set_status("正在关闭应用...")
        # 销毁窗口
        self.root.destroy()
        # 强制退出所有后台线程
        import sys
        sys.exit(0)

    def check_pi(self):
        def task():
            data = pi_get_json(self.pi_host.get(), "/status")
            self.set_pi_status("树莓派: 已连接")
            self.set_status("树莓派在线")
            self.log(json.dumps(data, ensure_ascii=False))
            self.info(f"树莓派状态：model_loaded={data.get('model_loaded')}")

        self.run_bg(task)

    def check_esp32(self):
        def task():
            probe_meta = {"source": "pc-probe", "filename": "probe.raw", "format": "raw", "width": 1, "height": 1}
            with socket.create_connection((self.esp32_host.get(), ESP32_PORT), timeout=10) as sock:
                sock.settimeout(10)
                send_packet(sock, probe_meta, b"\x00")
                meta, _ = receive_packet(sock)
                if meta.get("error"):
                    raise RuntimeError(meta["error"])
            self.set_esp32_status("ESP32: 已连接")
            self.set_status("ESP32在线")
            self.log(f"ESP32 已连接：{self.esp32_host.get()}:{ESP32_PORT}")

        self.run_bg(task)

    def clear_temp(self):
        """清除 TEMP 缓存（原始图）"""

        def task():
            ensure_dirs()
            files = image_files(TEMP_DIR)
            for f in files:
                f.unlink()

            # 刷新显示，不自动选择，清空所有图片显示
            def update_ui():
                self.refresh_original_list(auto_select=False)
                self.original_label.config(text="[无数据]", image="", fg="gray")
                self.processed_label.config(text="[无数据]", image="", fg="gray")
                self.heatmap_label.config(text="[无数据]", image="", fg="gray")
                self.current_image_path = None

            self.root.after(0, update_ui)

        self.run_bg(task)

    def clear_processed(self):
        """清空处理后图片（IMG_SAVE目录）"""

        def task():
            ensure_dirs()
            files = image_files(IMG_SAVE)
            for f in files:
                f.unlink()
            # 同时清空热力图
            heat_files = list(ROOT.glob("heat/*.jpg"))
            for f in heat_files:
                f.unlink()

            # 刷新显示，不自动选择，清空处理图和热力图显示
            def update_ui():
                self.refresh_original_list(auto_select=False)
                self.processed_label.config(text="[无数据]", image="", fg="gray")
                self.heatmap_label.config(text="[无数据]", image="", fg="gray")

            self.root.after(0, update_ui)

        self.run_bg(task)

    def shoot_with_receive(self):
        def task():
            count = int(self.capture_count_var.get())
            if count <= 0:
                raise ValueError("拍照次数必须大于 0")
            self.set_status(f"批量拍照中({count}张)...")

            # 用于存储接收到的图片
            received_paths = []

            def receive_with_capture(count, log):
                paths = receive_pi_images(count, log)
                received_paths.extend(paths)
                return paths

            # 启动接收线程
            receiver = threading.Thread(target=lambda: receive_with_capture(count, self.log), daemon=True)
            receiver.start()
            time.sleep(0.3)
            # 发送单次批量请求（首次+最多2次重试）
            received = False
            for attempt in range(3):
                query = urllib.parse.urlencode({"count": count})
                try:
                    if attempt == 0:
                        self.log(f"发送批量拍照请求: {count}张")
                    else:
                        self.log(f"拍照请求重试 ({attempt}/2): {count}张")
                    result = pi_get_json(self.pi_host.get(), f"/shoot?{query}")
                    self.log(json.dumps(result, ensure_ascii=False))
                    received = True
                    break
                except Exception as e:
                    if attempt < 2:  # 还有重试机会
                        self.log(f"拍照请求失败: {e}, 准备重试...")
                        time.sleep(0.5)
                    else:  # 最后一次失败
                        self.log(f"拍照请求最终失败: {e}")
            if not received:
                raise RuntimeError("拍照请求失败")
            # 等待接收完成
            receiver.join(timeout=max(60, count * 20))

            # 拍照完成，先只刷新原始图列表（不自动选择显示）
            self.root.after(0, lambda: self.refresh_original_list(auto_select=False))

            self.set_status("拍照完成，开始ESP32处理...")
            process_temp_with_esp32(self.esp32_host.get(), self.log)
            heat_dir = ROOT / "heat"
            heat_dir.mkdir(parents=True, exist_ok=True)
            for heat_file in heat_dir.glob("*.jpg"):
                heat_file.unlink()
            last_heatmap = generate_local_heatmaps_from_processed(self.log)
            if last_heatmap:
                self.root.after(0, lambda path=last_heatmap: self.show_heatmap(path))
            else:
                self.log("ESP处理完成，但 Grad-CAM 热力图未生成，请查看上方错误日志")
            self.set_status("拍照+处理完成")

            # 刷新并显示最新的处理后图片
            self.root.after(0, lambda: self.refresh_original_list(auto_select=True))

        self.run_bg(task)

    def train(self):
        def task():
            self.set_status("训练中...")
            train_keras_model(self.log)
            self.set_status("训练完成")
            self.info(f"TFLite模型：{TFLITE_PATH}")
            self.info(f"Keras模型：{TRAIN_RESULT / 'best_model.keras'}")
            self.info(f"训练曲线：{TRAIN_RESULT / 'training_curves.png'}")

        self.run_bg(task)

    def upload_model(self):
        self.run_bg(lambda: upload_model_to_pi(self.pi_host.get(), self.log))

    def process_esp32(self):
        self.run_bg(lambda: process_temp_with_esp32(self.esp32_host.get(), self.log))

    def infer_pi(self):
        """树莓派批量推理"""

        def task():
            self.set_status("树莓派批量推理中...")
            send_processed_to_pi(self.pi_host.get(), self.log, show_heatmap_callback=None)
            self.set_status("批量推理完成")

        self.run_bg(task)

    def generate_heatmap_pi(self):
        """本地批量生成热力图"""

        def task():
            self.set_status("生成热力图中...")
            last_heatmap = generate_local_heatmaps_from_processed(self.log)
            if last_heatmap:
                self.root.after(0, lambda path=last_heatmap: self.show_heatmap(path))
            self.set_status("热力图生成完成")

        self.run_bg(task)

    def refresh_original_list(self, auto_select=True):
        """刷新原始图列表（TEMP目录）

        Args:
            auto_select: 是否自动选择最后一张并触发三栏显示
        """
        files = sorted(image_files(TEMP_DIR))
        if files:
            # 使用数字索引作为显示名
            self.original_files = files
            display_names = [f"{i + 1}. {f.name}" for i, f in enumerate(files)]
            self.original_selector['values'] = display_names
            if auto_select:
                # 自动选择最后一个（最新的）并显示
                self.original_selector.current(len(display_names) - 1)
                self.on_original_selected(None)
            self.log(f"原始图列表已刷新: {len(files)} 张")
        else:
            self.original_selector['values'] = []
            self.original_files = []
            self.selected_original_idx = None
            self.original_label.config(text="[无数据]", image="", fg="gray")
            self.processed_label.config(text="[无数据]", image="", fg="gray")
            self.heatmap_label.config(text="[无数据]", image="", fg="gray")

    def on_original_selected(self, event):
        """选择原始图时更新三栏视图（绑定显示）"""
        idx = self.original_selector.current()
        if idx < 0 or not self.original_files or idx >= len(self.original_files):
            return

        self.selected_original_idx = idx
        original_path = self.original_files[idx]

        # 显示左侧原始图
        self.root.after(0, lambda path=original_path: self.show_original_image(path))

        # 查找对应的处理后图片（IMG_SAVE中相同序号）
        processed_path = None
        processed_files = image_files(IMG_SAVE)
        for f in processed_files:
            # 匹配序号，如 1_6.bmp 对应第1张原始图
            if f.name.startswith(f"{idx + 1}_") and f.name.endswith("_6.bmp"):
                processed_path = f
                break

        # 显示中间处理后图片（如果存在）
        if processed_path:
            self.root.after(0, lambda path=processed_path: self.show_processed_image(path))
            self.current_image_path = str(processed_path)  # 设置当前推理路径
            processed_status = "已处理"
        else:
            self.processed_label.config(text="[无数据]", image="", fg="gray")
            self.current_image_path = None
            processed_status = "未处理"

        # 查找并显示右侧热力图（如果存在）
        heatmap_path = ROOT / "heat" / f"{idx + 1}_heatmap.jpg"
        if processed_path and (
                not heatmap_path.exists() or heatmap_path.stat().st_mtime < Path(__file__).stat().st_mtime):
            self.log(f"第 {idx + 1} 组热力图不存在或已过期，重新生成...")
            new_heatmap = generate_local_heatmaps_from_processed(self.log)
            if new_heatmap:
                heatmap_path = ROOT / "heat" / f"{idx + 1}_heatmap.jpg"
        if heatmap_path.exists():
            self.root.after(0, lambda path=heatmap_path: self.show_heatmap(path))
            heatmap_status = "已生成"
        else:
            self.heatmap_label.config(text="[无数据]", image="", fg="gray")
            heatmap_status = "未生成"

        self.log(f"查看第 {idx + 1} 组图片 - 原始图|处理图({processed_status})|热力图({heatmap_status})")

    def refresh_image_list(self):
        """刷新可选图片列表（用于推理选择）"""
        files = image_files(IMG_SAVE)
        target_files = [p for p in files if p.name.endswith("_6.bmp")]
        if target_files:
            file_names = [p.name for p in target_files]
            self.image_selector['values'] = file_names
            # 自动选择第一个
            if not self.selected_image_var.get() or self.selected_image_var.get() not in file_names:
                self.selected_image_var.set(file_names[0])
                self.on_image_selected(None)
            self.log(f"图片列表已刷新: {len(file_names)} 张")
        else:
            self.image_selector['values'] = []
            self.selected_image_var.set("")
            self.current_image_path = None
            self.log("IMG_SAVE 中没有可用的 _6.bmp 图片")

    def on_image_selected(self, event):
        """当选中图片时显示预览"""
        selected_name = self.selected_image_var.get()
        if not selected_name:
            return

        # 查找完整路径
        files = image_files(IMG_SAVE)
        for f in files:
            if f.name == selected_name:
                self.current_image_path = str(f)
                # 在中间预览窗口显示选中的原图
                self.root.after(0, lambda path=f: self.show_capture_image(path))
                # 检查是否已推理
                has_inferred = self.current_image_path in self.inferred_images
                status_text = "✓已推理" if has_inferred else "⚠未推理"
                # 更新窗口标题显示选中的图片和推理状态
                self.root.title(f"粒子径迹采集与识别控制台 - 选中: {selected_name} [{status_text}]")
                if has_inferred:
                    self.log(f"已选择图片: {selected_name} (已推理)")
                else:
                    self.log(f"已选择图片: {selected_name} (未推理)")
                return

    def infer_selected(self):
        """推理选中的单张图片"""
        if not self.current_image_path:
            self.log("请先选择一张图片")
            return

        def task():
            self.set_status("单张推理中...")
            result = send_single_image_to_pi(
                self.pi_host.get(),
                self.current_image_path,
                self.log,
                show_heatmap_callback=None,
                generate_heatmap=False
            )
            if result:
                # 标记该图片已推理
                self.inferred_images.add(self.current_image_path)
                # 更新窗口标题显示已推理状态
                selected_name = Path(self.current_image_path).name
                self.root.after(0, lambda: self.root.title(
                    f"粒子径迹采集与识别控制台 - 选中: {selected_name} [✓已推理]"
                ))
            self.set_status("推理完成")

        self.run_bg(task)

    def generate_heatmap_selected(self):
        """为选中的单张图片生成热力图"""
        if not self.current_image_path:
            self.log("请先选择一张图片")
            return

        def task():
            self.set_status("单张热力图生成中...")
            heatmap_path = generate_local_heatmaps_from_processed(self.log)
            if heatmap_path:
                self.root.after(0, lambda p=heatmap_path: self.show_heatmap(p))
                self.log(f"热力图生成完成: {heatmap_path}")
            else:
                self.log("热力图生成失败")
            self.set_status("热力图生成完成" if heatmap_path else "热力图生成失败")

        self.run_bg(task)

    def add_images(self):
        ensure_dirs()
        paths = filedialog.askopenfilenames(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp")])
        for p in paths:
            src = Path(p)
            dst = TEMP_DIR / src.name
            dst.write_bytes(src.read_bytes())
            self.log(f"已加入 TEMP：{dst.name}")


def main():
    ensure_dirs()
    root = Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()