from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


WIDTH = 2000
HEIGHT = 1180
SCALE = 2
FONT_REGULAR = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"

BG = "#F6F7F9"
INK = "#172033"
MUTED = "#5D687C"
LINE = "#8A94A6"
PANEL = "#FFFFFF"


def font(size: int, bold: bool = False):
    path = FONT_BOLD if bold else FONT_REGULAR
    return ImageFont.truetype(path, size * SCALE)


def sx(value):
    return int(round(value * SCALE))


def rounded(draw, box, radius=18, fill=PANEL, outline="#D8DEE8", width=2):
    draw.rounded_rectangle(
        [sx(box[0]), sx(box[1]), sx(box[2]), sx(box[3])],
        radius=sx(radius),
        fill=fill,
        outline=outline,
        width=sx(width),
    )


def text(draw, xy, value, size, color=INK, bold=False, anchor=None):
    draw.text(
        (sx(xy[0]), sx(xy[1])),
        value,
        font=font(size, bold),
        fill=color,
        anchor=anchor,
    )


def centered_text(draw, center_x, y, value, size, color=INK, bold=False):
    draw.text(
        (sx(center_x), sx(y)),
        value,
        font=font(size, bold),
        fill=color,
        anchor="ma",
    )


def arrow(draw, start, end, color=LINE, width=4, dashed=False):
    x1, y1 = start
    x2, y2 = end
    if dashed:
        length = math.hypot(x2 - x1, y2 - y1)
        segments = max(1, int(length // 18))
        for index in range(segments):
            if index % 2:
                continue
            a = index / segments
            b = min((index + 1) / segments, 1.0)
            draw.line(
                [
                    sx(x1 + (x2 - x1) * a),
                    sx(y1 + (y2 - y1) * a),
                    sx(x1 + (x2 - x1) * b),
                    sx(y1 + (y2 - y1) * b),
                ],
                fill=color,
                width=sx(width),
            )
    else:
        draw.line([sx(x1), sx(y1), sx(x2), sx(y2)], fill=color, width=sx(width))
    angle = math.atan2(y2 - y1, x2 - x1)
    size = 13
    points = [
        (x2, y2),
        (
            x2 - size * math.cos(angle - math.pi / 6),
            y2 - size * math.sin(angle - math.pi / 6),
        ),
        (
            x2 - size * math.cos(angle + math.pi / 6),
            y2 - size * math.sin(angle + math.pi / 6),
        ),
    ]
    draw.polygon([(sx(x), sx(y)) for x, y in points], fill=color)


def pill(draw, box, label, fill, fg, size=17):
    rounded(draw, box, radius=(box[3] - box[1]) / 2, fill=fill, outline=fill, width=1)
    center_x = (box[0] + box[2]) / 2
    center_y = (box[1] + box[3]) / 2
    draw.text(
        (sx(center_x), sx(center_y)),
        label,
        font=font(size, True),
        fill=fg,
        anchor="mm",
    )


def stage_card(draw, x, y, width, height, number, title, lines, color, light):
    rounded(draw, (x, y, x + width, y + height), radius=20, fill=PANEL)
    draw.rounded_rectangle(
        [sx(x), sx(y), sx(x + width), sx(y + 8)],
        radius=sx(8),
        fill=color,
        outline=color,
    )
    draw.ellipse(
        [
            sx(x + 18),
            sx(y + 25),
            sx(x + 56),
            sx(y + 63),
        ],
        fill=light,
        outline=color,
        width=sx(2),
    )
    draw.text(
        (sx(x + 37), sx(y + 44)),
        str(number),
        font=font(17, True),
        fill=color,
        anchor="mm",
    )
    text(draw, (x + 70, y + 28), title, 22, INK, True)
    for index, line in enumerate(lines):
        text(draw, (x + 20, y + 80 + index * 30), line, 16, MUTED)


def main():
    image = Image.new("RGB", (WIDTH * SCALE, HEIGHT * SCALE), BG)
    draw = ImageDraw.Draw(image)

    # Title and subtitle.
    text(draw, (54, 34), "FAST-LIVO2 Mesh 条件分层高斯渲染 Pipeline", 45, INK, True)
    text(
        draw,
        (56, 94),
        "固定位姿局部建图 → Mesh 置信度 → 软可见性门控 → 固定预算训练与消融",
        22,
        MUTED,
    )
    pill(
        draw,
        (1642, 48, 1868, 88),
        "MVP · fixed Gaussian budget",
        "#E8F1FF",
        "#2459C4",
        17,
    )
    pill(
        draw,
        (1884, 48, 1950, 88),
        "24W",
        "#E6F6EF",
        "#187B4E",
        17,
    )

    colors = [
        ("#356DDE", "#EAF0FF"),
        ("#12897C", "#E6F6F3"),
        ("#7B57C8", "#F0ECFF"),
        ("#C06B12", "#FFF2E2"),
        ("#C23D4A", "#FDECEF"),
        ("#287A9C", "#E7F4F8"),
        ("#25824D", "#E9F7EE"),
    ]
    cards = [
        ("01 数据与标定", ["FAST-LIVO2 bag", "图像 + 位姿 + 配准点云", "时间同步 / 时空切分"]),
        ("02 局部几何", ["训练段 LiDAR 融合", "VDBFusion TSDF / SDF", "后备：Open3D Poisson"]),
        ("03 Mesh 缓冲", ["raycast 首命中深度", "TSDF 权重 / 密度置信度", "分辨率与相机严格对齐"]),
        ("04 高斯初始化", ["表面零等值面采样", "法向 / 切向尺度", "可选窄带残差层"]),
        ("05 可见性门控", ["中心投影到屏幕", "采样 D_M, c_M", "none / hard / soft"]),
        ("06 高斯渲染", ["alpha′ = alpha · gate", "gsplat 深度排序合成", "RGB / alpha / depth"]),
        ("07 训练与评测", ["图像光度 + SSIM", "同预算 / 同迭代", "退化 Mesh 与失败案例"]),
    ]
    card_y = 165
    card_h = 205
    card_w = 246
    xs = [54 + index * 272 for index in range(7)]
    for index, (title, lines) in enumerate(cards):
        color, light = colors[index]
        stage_card(draw, xs[index], card_y, card_w, card_h, index + 1, title, lines, color, light)
        if index < 6:
            arrow(
                draw,
                (xs[index] + card_w + 5, card_y + card_h / 2),
                (xs[index + 1] - 5, card_y + card_h / 2),
                width=3,
            )

    # Core method panel.
    rounded(draw, (54, 420, 1030, 725), radius=24, fill="#0F1B31", outline="#0F1B31", width=2)
    text(draw, (88, 448), "核心机制：Mesh-conditioned probabilistic visibility", 27, "#FFFFFF", True)
    text(
        draw,
        (88, 494),
        "Mesh 先验不是硬真值；置信度越低，允许的可见深度带越宽。",
        19,
        "#B9C6DA",
    )
    formula_y = 540
    rounded(draw, (88, formula_y, 996, 622), radius=16, fill="#172944", outline="#263C5B", width=2)
    text(draw, (116, 558), "margin = m0 + (1 − c_M) · m_u", 26, "#EAF1FF", True)
    text(
        draw,
        (116, 596),
        "g_i = σ((D_M(u_i) + margin − z_i) / τ)     alpha′_i = alpha_i · g_i",
        24,
        "#EAF1FF",
        True,
    )
    text(
        draw,
        (90, 650),
        "梯度路径：Gaussian mean → z_i / u_i → gate → opacity → rasterized RGB",
        18,
        "#C8D5E7",
    )
    text(
        draw,
        (90, 684),
        "Mesh depth / confidence 使用 stop-gradient；不需要可微 Mesh 光栅化。",
        18,
        "#C8D5E7",
    )

    # Gate modes.
    gate_x = 1080
    rounded(draw, (gate_x, 420, 1946, 725), radius=24, fill=PANEL)
    text(draw, (1112, 448), "三种对照必须共享相同预算、相机与 Mesh", 25, INK, True)
    modes = [
        ("NO GATE", "纯表面高斯基线", "#F1F3F6", "#4F5D73"),
        ("HARD GATE", "0 / 1 深度测试\n容易误删有效细节", "#FEECEF", "#B33642"),
        ("SOFT GATE", "置信度扩展 margin\n平滑可微，容忍噪声", "#E8F7EF", "#237949"),
    ]
    mode_xs = [1112, 1356, 1600]
    for x, (name, body, fill, fg) in zip(mode_xs, modes):
        rounded(draw, (x, 500, x + 300, 680), radius=18, fill=fill, outline="#E2E6EE", width=2)
        text(draw, (x + 22, 520), name, 20, fg, True)
        body_lines = body.split("\n")
        for index, line in enumerate(body_lines):
            text(draw, (x + 22, 564 + index * 34), line, 18, INK if index == 0 else MUTED)
    text(
        draw,
        (1114, 696),
        "Gate 的比较对象是同一 Mesh 和同一高斯容量，而不是不同训练容量。",
        17,
        MUTED,
    )
    arrow(draw, (1218, 340), (1218, 414), color="#C23D4A", width=4)

    # Experiment strip.
    strip_y = 765
    rounded(draw, (54, strip_y, 1946, 918), radius=22, fill="#FFFFFF", outline="#D9E0EA", width=2)
    text(draw, (84, 787), "实验证据链", 22, INK, True)
    evidence = [
        ("A", "干净 Mesh", "硬门控 vs 软门控", "#EAF0FF", "#356DDE"),
        ("B", "3 cm 噪声 / 偏置", "鲁棒性是否提升", "#E6F6F3", "#12897C"),
        ("C", "20% 缺面 / 边缘断裂", "错误遮挡是否下降", "#F0ECFF", "#7B57C8"),
        ("D", "固定预算 + 留出视角", "图像 / 伪影 / FPS", "#FFF2E2", "#C06B12"),
    ]
    evidence_xs = [84, 548, 1012, 1476]
    for x, (letter, title, body, fill, fg) in zip(evidence_xs, evidence):
        rounded(draw, (x, 824, x + 400, 888), radius=15, fill=fill, outline=fill, width=1)
        draw.ellipse([sx(x + 16), sx(839), sx(x + 52), sx(875)], fill=fg)
        draw.text(
            (sx(x + 34), sx(857)),
            letter,
            font=font(16, True),
            fill="#FFFFFF",
            anchor="mm",
        )
        text(draw, (x + 68, 832), title, 18, fg, True)
        text(draw, (x + 68, 858), body, 16, MUTED)

    # Bottom decision cards and feedback loop.
    decision_y = 948
    bottom_cards = [
        (54, 640, "训练目标", ["L = (1−λ)L1 + λ(1−SSIM)", "固定高斯数 · 固定迭代数"], "#356DDE", "#EAF0FF"),
        (722, 640, "评测指标", ["PSNR / SSIM / LPIPS", "针状贡献 · 后方泄漏 · 错误遮挡", "显存 / FPS / 失败案例"], "#25824D", "#E9F7EE"),
        (1390, 556, "研究 Gate", ["软门控在退化 Mesh 上无稳定优势", "→ 停止三层与 CUDA，先修 Mesh"], "#C06B12", "#FFF2E2"),
    ]
    for x, width, title, lines, color, light in bottom_cards:
        rounded(draw, (x, decision_y, x + width, 1124), radius=20, fill=PANEL, outline=f"{color}70", width=2)
        draw.rounded_rectangle(
            [sx(x), sx(decision_y), sx(x + width), sx(decision_y + 8)],
            radius=sx(8),
            fill=color,
            outline=color,
        )
        text(draw, (x + 24, decision_y + 28), title, 22, color, True)
        for index, line in enumerate(lines):
            text(draw, (x + 24, decision_y + 72 + index * 30), line, 17, MUTED)
    arrow(draw, (694, decision_y + 88), (718, decision_y + 88), color="#5D687C", width=3)
    arrow(draw, (1362, decision_y + 88), (1386, decision_y + 88), color="#5D687C", width=3)

    # Feedback path from evaluation back to gate.
    feedback = [(1740, 948), (1740, 746), (1705, 746)]
    arrow(draw, feedback[0], feedback[1], color="#C06B12", width=3, dashed=True)
    arrow(draw, feedback[1], feedback[2], color="#C06B12", width=3, dashed=True)
    text(draw, (1752, 915), "反馈：保留 / 回退 / 转向", 16, "#A15B14", True)

    # Footer.
    text(
        draw,
        (56, 1145),
        "主路径对应 mesh_layered_gs：fastlivo_export → build_mesh → mesh_depth → mesh_init → visibility → trainer",
        16,
        "#7A8496",
    )

    output = Path(__file__).resolve().parents[1] / "docs" / "mesh_layered_gs_pipeline.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    image = image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    image.save(output, quality=95)
    print(output)


if __name__ == "__main__":
    main()
