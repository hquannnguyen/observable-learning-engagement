#!/usr/bin/env python3
"""Desktop video analysis demo app for observable learning participation."""
from __future__ import annotations

from bisect import bisect_left
from pathlib import Path
from queue import Empty, Queue
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.reviewed_ensemble import (
    BLEND_FULL50,
    REVIEWED_CLASSWISE_V2,
    REVIEWED_HIGH_LOW,
    analyze_video_with_ensemble,
)

SAMPLE_VIDEO = ROOT / "data" / "sample" / "lop_hoc_mau_pexels_8198511.mp4"

BG, PANEL, INK, MUTED, ACCENT = "#edf2f5", "#ffffff", "#14283a", "#4c6475", "#006d66"
COLORS = {"HIGH": "#006d66", "MODERATE": "#976000", "LOW": "#b32b48", "UNCERTAIN": "#586775"}
BGR = {"HIGH": (102, 109, 0), "MODERATE": (0, 125, 173), "LOW": (72, 43, 179), "UNCERTAIN": (117, 103, 88)}
NAMES = {"HIGH": "Cao", "MODERATE": "Vừa", "LOW": "Thấp", "UNCERTAIN": "Chưa chắc"}
MODEL_OPTIONS = {
    "Mô hình hiệu chỉnh V2 (F1 0.543)": REVIEWED_CLASSWISE_V2,
    "Mô hình thử Cao–Thấp (F1 0.518)": REVIEWED_HIGH_LOW,
    "Mô hình gốc blend_full50 (F1 0.491)": BLEND_FULL50,
}
MODEL_NAMES = {value: key for key, value in MODEL_OPTIONS.items()}
REASONS = {
    "ACCEPTED": "Đủ điều kiện",
    "LOW_VISIBILITY": "Thiếu điểm khớp quan sát được",
    "LOW_KEYPOINT_CONF": "Điểm khớp kém tin cậy",
    "LOW_MODEL_CONF": "Điểm dự đoán thấp",
}


def timestamp(ms: float) -> str:
    seconds = round(float(ms) / 1000, 1)
    minutes, seconds = divmod(seconds, 60)
    return f"{int(minutes):02d}:{seconds:04.1f}"


class VideoDemoApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.video = self.capture = self.results = self.photo = self.frame = None
        self.frame_index = -1
        self.fps = self.frames = 0
        self.playing = self.busy = False
        self.play_job = None
        self.update_slider = False
        self.events: Queue = Queue()
        self.track_data, self.pose_time, self.pose_rows = {}, [], []
        self.track = tk.StringVar()
        self.model_choice = tk.StringVar(value=next(iter(MODEL_OPTIONS)))
        self.status = tk.StringVar(value="Chọn video lớp học (hoặc Video mẫu) để bắt đầu.")
        self.filename = tk.StringVar(value="Chưa chọn video")
        self.clock = tk.StringVar(value="00:00.0 / 00:00.0")
        self.track_summary = tk.StringVar(value="Kết quả hiển thị sau khi phân tích.")
        self.marker = tk.StringVar(value="")
        self._build()
        self.root.after(100, self.poll)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _build(self) -> None:
        r = self.root
        r.title("Phân tích mức tham gia học tập · CVF25PRJ10")
        r.geometry(f"{min(1280, r.winfo_screenwidth() - 32)}x{min(810, r.winfo_screenheight() - 84)}")
        r.minsize(1020, 680)
        r.configure(bg=BG)
        style = ttk.Style(r)
        style.theme_use("clam")
        style.configure("TButton", font=("Segoe UI", 10), padding=(10, 7))
        style.configure("Accent.TButton", background=ACCENT, foreground="white")
        style.map("Accent.TButton", background=[("disabled", "#718881"), ("active", "#005650")])
        style.configure("Treeview", font=("Segoe UI", 10), rowheight=29, background=PANEL, fieldbackground=PANEL)
        style.configure("Treeview.Heading", font=("Segoe UI Semibold", 10), background="#e4edf1")
        style.configure("TCombobox", padding=4)

        header = tk.Frame(r, bg="#153042", padx=23, pady=14)
        header.pack(fill="x")
        tk.Label(
            header, text="Phân tích mức tham gia học tập", fg="#ffffff", bg="#153042", font=("Segoe UI Semibold", 21)
        ).pack(anchor="w")
        tk.Label(
            header,
            text="CVF25PRJ10   ·   Hành vi quan sát được   ·   YOLO11m-Pose + ByteTrack + Tổ hợp TCN/LogReg",
            fg="#b9d9e0",
            bg="#153042",
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(3, 0))

        controls = tk.Frame(r, bg=BG, padx=20, pady=10)
        controls.pack(fill="x")
        self.open = ttk.Button(controls, text="Mở video…", command=self.open_video)
        self.open.pack(side="left")
        self.open_sample = ttk.Button(
            controls,
            text="Video mẫu",
            command=lambda: self.load_video(SAMPLE_VIDEO),
            state="normal" if SAMPLE_VIDEO.is_file() else "disabled",
        )
        self.open_sample.pack(side="left", padx=(6, 0))
        self.run = ttk.Button(
            controls, text="Phân tích video", style="Accent.TButton", command=self.start, state="disabled"
        )
        self.run.pack(side="left", padx=8)
        tk.Label(controls, textvariable=self.filename, fg=INK, bg=BG, font=("Segoe UI", 10), width=32, anchor="w").pack(
            side="left", padx=4
        )
        self.export = ttk.Button(controls, text="Xuất CSV…", command=self.save_csv, state="disabled")
        self.export.pack(side="right")
        self.model_picker = ttk.Combobox(
            controls, textvariable=self.model_choice, values=tuple(MODEL_OPTIONS), state="readonly", width=30
        )
        self.model_picker.pack(side="right", padx=8)

        content = tk.Frame(r, bg=BG, padx=20)
        content.pack(fill="both", expand=True)
        content.columnconfigure(0, weight=5)
        content.columnconfigure(1, weight=4, minsize=406)
        content.rowconfigure(0, weight=1)
        left = tk.Frame(content, bg=PANEL, padx=12, pady=12)
        left.grid(row=0, column=0, padx=(0, 10), sticky="nsew")
        tk.Label(left, text="Video và kết quả theo thời gian", fg=INK, bg=PANEL, font=("Segoe UI Semibold", 13)).pack(
            anchor="w", pady=(0, 8)
        )
        self.viewer = tk.Canvas(left, bg="#172a39", highlightthickness=0, width=480, height=300)
        self.viewer.pack(fill="both", expand=True)
        self.viewer.bind("<Configure>", lambda _: self.paint())
        playbar = tk.Frame(left, bg=PANEL, pady=5)
        playbar.pack(fill="x")
        self.play = ttk.Button(playbar, text="Phát", width=8, command=self.toggle, state="disabled")
        self.play.pack(side="left")
        self.slider = ttk.Scale(playbar, command=self.seek, from_=0, to=1, state="disabled")
        self.slider.pack(side="left", fill="x", expand=True, padx=10)
        tk.Label(playbar, textvariable=self.clock, bg=PANEL, fg=MUTED, font=("Consolas", 10)).pack(side="left")
        legend = tk.Frame(left, bg=PANEL)
        legend.pack(fill="x", pady=(6, 0))
        for key, name in NAMES.items():
            tk.Label(legend, text=f"●  {name}", fg=COLORS[key], bg=PANEL, font=("Segoe UI Semibold", 10)).pack(
                side="left", padx=(0, 13)
            )

        right = tk.Frame(content, bg=PANEL, padx=12, pady=12)
        right.grid(row=0, column=1, sticky="nsew")
        tk.Label(right, text="Kết quả theo người được theo dõi", fg=INK, bg=PANEL, font=("Segoe UI Semibold", 13)).pack(
            anchor="w"
        )
        self.picker = ttk.Combobox(right, textvariable=self.track, state="disabled", width=22)
        self.picker.pack(anchor="w", pady=7)
        self.picker.bind("<<ComboboxSelected>>", self.change_track)
        tk.Label(
            right, textvariable=self.track_summary, bg=PANEL, fg=INK, justify="left", anchor="w", font=("Segoe UI", 10)
        ).pack(fill="x")
        tk.Label(
            right,
            textvariable=self.marker,
            bg=PANEL,
            fg=MUTED,
            justify="left",
            anchor="w",
            font=("Segoe UI", 9),
            wraplength=360,
        ).pack(fill="x", pady=(3, 5))
        rows_box = tk.Frame(right, bg=PANEL)
        rows_box.pack(fill="both", expand=True)
        self.table = ttk.Treeview(
            rows_box,
            columns=("start", "end", "label", "candidate", "score"),
            show="headings",
            selectmode="browse",
            height=6,
        )
        self.table.pack(side="left", fill="both", expand=True)
        bar = ttk.Scrollbar(rows_box, orient="vertical", command=self.table.yview)
        bar.pack(side="right", fill="y")
        self.table.configure(yscrollcommand=bar.set)
        headings = ("Bắt đầu", "Kết thúc", "Kết quả", "Gợi ý", "Điểm")
        widths = (70, 70, 105, 65, 65)
        for col, heading, width in zip(self.table["columns"], headings, widths):
            self.table.heading(col, text=heading)
            self.table.column(col, width=width, minwidth=50, anchor="center")
        for label, color in COLORS.items():
            self.table.tag_configure(label, foreground=color)
        self.table.bind("<<TreeviewSelect>>", self.select_window)
        tk.Label(right, text="Chọn dòng để tua video và xem lý do.", fg=MUTED, bg=PANEL, font=("Segoe UI", 9)).pack(
            anchor="w", pady=(6, 0)
        )

        footer = tk.Frame(r, bg=BG, padx=20, pady=8)
        footer.pack(fill="x")
        self.progress = ttk.Progressbar(footer, mode="indeterminate", length=100)
        tk.Label(footer, textvariable=self.status, fg=MUTED, bg=BG, font=("Segoe UI", 10)).pack(side="left")
        self.paint()

    def open_video(self) -> None:
        filename = filedialog.askopenfilename(
            title="Mở video lớp học",
            filetypes=[("Video", "*.mp4 *.mov *.avi *.mkv *.m4v *.webm"), ("Tất cả tệp", "*.*")],
        )
        if filename:
            self.load_video(Path(filename))

    def load_video(self, path: Path) -> None:
        if not path.is_file():
            messagebox.showerror("Mở video", f"Không tìm thấy tệp video: {path}")
            return
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, frame = cap.read()
        if not ok or fps <= 0 or frames < 1:
            cap.release()
            messagebox.showerror("Mở video", "Không đọc được video. Hãy thử video MP4 có thể phát trên máy.")
            return
        self.stop()
        if self.capture is not None:
            self.capture.release()
        self.capture, self.video, self.fps, self.frames = cap, path, fps, frames
        self.frame, self.frame_index = frame, 0
        self.filename.set(path.name)
        self.results = None
        self.track_data, self.pose_time, self.pose_rows = {}, [], []
        self.track.set("")
        self.table.delete(*self.table.get_children())
        self.picker.configure(values=(), state="disabled")
        self.track_summary.set("Kết quả hiển thị sau khi phân tích.")
        self.marker.set("")
        self.slider.configure(to=max(1, frames - 1), state="normal")
        self.run.configure(state="normal")
        self.play.configure(state="normal")
        self.export.configure(state="disabled")
        self.update_position()
        self.status.set("Video đã sẵn sàng. Bấm Phân tích video để chạy mô hình.")
        self.paint()

    def start(self) -> None:
        if self.busy or self.video is None:
            return
        self.stop()
        self.busy = True
        self.run.configure(state="disabled")
        self.open.configure(state="disabled")
        self.open_sample.configure(state="disabled")
        self.model_picker.configure(state="disabled")
        self.progress.pack(side="right")
        self.progress.start(12)
        self.status.set("Đang chuẩn bị bộ suy luận…")
        model_id = MODEL_OPTIONS[self.model_choice.get()]
        threading.Thread(target=self.run_inference, args=(self.video, model_id), daemon=True).start()

    def run_inference(self, path: Path, model_id: str) -> None:
        try:
            result = analyze_video_with_ensemble(
                path, lambda msg: self.events.put(("stage", msg)), mode=model_id
            )
        except Exception as error:
            self.events.put(("error", str(error)))
        else:
            self.events.put(("result", result))

    def poll(self) -> None:
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "stage":
                    self.status.set(value)
                    self.marker.set(value)
                    continue
                self.busy = False
                self.progress.stop()
                self.progress.pack_forget()
                self.run.configure(state="normal")
                self.open.configure(state="normal")
                self.open_sample.configure(state="normal" if SAMPLE_VIDEO.is_file() else "disabled")
                self.model_picker.configure(state="readonly")
                if kind == "result":
                    self.show_results(*value)
                else:
                    self.status.set("Chưa phân tích được video.")
                    self.marker.set(value)
                    messagebox.showerror("Phân tích video", value)
        except Empty:
            pass
        self.root.after(100, self.poll)

    def show_results(self, results, poses) -> None:
        self.results = results
        self.pose_time, self.pose_rows = [], []
        for time_ms, rows in poses.groupby("timestamp_ms", sort=True):
            self.pose_time.append(time_ms)
            self.pose_rows.append(list(rows.itertuples(index=False)))
        self.export.configure(state="normal")
        self.track_data = {}
        for track_id, rows in self.results.groupby("track_id"):
            key = f"Track {track_id}"
            rows = rows.sort_values("t_start_ms")
            centers = ((rows.t_start_ms + rows.t_end_ms) / 2).tolist()
            self.track_data[key] = (centers, list(rows.itertuples(index=False)))
        self.picker.configure(values=tuple(self.track_data), state="readonly")
        self.picker.current(0)
        count = int(self.results.gated_label.ne("UNCERTAIN").sum())
        model_name = MODEL_NAMES.get(self.results["model"].iat[0], self.results["model"].iat[0])
        self.status.set(
            f"{model_name}  ·  {len(self.track_data)} track  ·  {len(self.results):,} cửa sổ  ·  "
            f"{count:,} có mức   ·  {len(self.results) - count:,} chưa chắc"
        )
        self.change_track()

    def change_track(self, _event=None) -> None:
        self.show_track()
        centers, _ = self.track_data[self.track.get()]
        now = self.frame_index * 1000 / self.fps
        index = min(range(len(centers)), key=lambda i: abs(centers[i] - now))
        self.table.selection_set(str(index))
        self.table.see(str(index))

    def show_track(self) -> None:
        self.table.delete(*self.table.get_children())
        _, rows = self.track_data[self.track.get()]
        counts = {key: 0 for key in NAMES}
        for i, row in enumerate(rows):
            counts[row.gated_label] += 1
            self.table.insert(
                "",
                "end",
                iid=str(i),
                values=(
                    timestamp(row.t_start_ms),
                    timestamp(row.t_end_ms),
                    NAMES[row.gated_label],
                    NAMES[row.pred_label],
                    f"{row.score:.1%}",
                ),
                tags=(row.gated_label,),
            )
        self.track_summary.set("   ·   ".join(f"{NAMES[key]} {count}" for key, count in counts.items()))
        self.marker.set("Gợi ý là lớp có điểm mô hình cao nhất.")
        self.paint()

    def select_window(self, _event=None) -> None:
        selected = self.table.selection()
        if selected:
            self.stop()
            centers, rows = self.track_data[self.track.get()]
            i = int(selected[0])
            row = rows[i]
            reason = (
                "Đủ điều kiện nhờ khớp thân trên"
                if row.accepted_by_upper_body
                else REASONS.get(row.gate_reason, row.gate_reason)
            )
            upper = row.mean_upper_body_visible_ratio
            visibility = f"Toàn thân {row.mean_visible_ratio:.0%}"
            if upper is not None:
                visibility += f" · Thân trên {upper:.0%}"
            self.marker.set(
                f"{reason}\n{visibility}\nCao {row.p_high:.1%}  ·  Vừa {row.p_moderate:.1%}  ·  Thấp {row.p_low:.1%}"
            )
            self.seek(round(centers[i] * self.fps / 1000))

    def save_csv(self) -> None:
        filename = filedialog.asksaveasfilename(
            title="Lưu kết quả toàn video",
            defaultextension=".csv",
            initialfile=f"{self.video.stem}_tham_gia.csv",
            filetypes=[("CSV", "*.csv")],
        )
        if filename:
            try:
                self.results.to_csv(filename, index=False, encoding="utf-8-sig")
            except OSError as error:
                messagebox.showerror("Lưu CSV", str(error))
            else:
                self.status.set(f"Đã xuất {len(self.results):,} cửa sổ ra CSV.")

    def seek(self, value) -> None:
        if self.update_slider or self.capture is None:
            return
        self.stop()
        index = min(self.frames - 1, max(0, round(float(value))))
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self.capture.read()
        if ok:
            self.frame, self.frame_index = frame, index
            self.update_position()
            self.paint()

    def update_position(self) -> None:
        self.update_slider = True
        self.slider.set(self.frame_index)
        self.update_slider = False
        self.clock.set(f"{timestamp(self.frame_index / self.fps * 1000)} / {timestamp(self.frames / self.fps * 1000)}")

    def stop(self) -> None:
        if self.play_job is not None:
            self.root.after_cancel(self.play_job)
            self.play_job = None
        self.playing = False
        self.play.configure(text="Phát")

    def toggle(self) -> None:
        if self.playing:
            self.stop()
        else:
            if self.frame_index >= self.frames - 1:
                self.seek(0)
            self.playing = True
            self.play.configure(text="Tạm dừng")
            self.next_frame()

    def next_frame(self) -> None:
        self.play_job = None
        if not self.playing:
            return
        started = time.perf_counter()
        ok, frame = self.capture.read()
        if not ok:
            self.stop()
            return
        self.frame, self.frame_index = frame, self.frame_index + 1
        self.update_position()
        self.paint()
        delay = max(1, round(1000 / self.fps - 1000 * (time.perf_counter() - started)))
        self.play_job = self.root.after(delay, self.next_frame)

    def paint(self) -> None:
        c = self.viewer
        c.delete("all")
        width, height = max(1, c.winfo_width()), max(1, c.winfo_height())
        if self.frame is None:
            c.create_text(width / 2, height / 2, text="Mở video lớp học để xem ở đây", fill="#d7e7ee", font=("Segoe UI", 12))
            return
        h, w = self.frame.shape[:2]
        ratio = min(width / w, height / h)
        frame = cv2.resize(self.frame, (max(1, int(w * ratio)), max(1, int(h * ratio))))
        if self.pose_time:
            self.overlay(frame, ratio)
        self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        c.create_image(width / 2, height / 2, image=self.photo)

    def overlay(self, frame, scale: float) -> None:
        now = self.frame_index * 1000 / self.fps
        index = bisect_left(self.pose_time, now)
        near = min(
            range(max(0, index - 1), min(len(self.pose_time), index + 1)),
            key=lambda j: abs(self.pose_time[j] - now),
        )
        if abs(self.pose_time[near] - now) > 125:
            return
        for box in self.pose_rows[near]:
            key = f"Track {box.track_id}"
            entry = self.track_data.get(key)
            if entry is None:
                continue
            centers, rows = entry
            i = bisect_left(centers, now)
            candidates = (rows[j] for j in range(max(0, i - 1), min(len(rows), i + 1)))
            window = min(
                (row for row in candidates if row.t_start_ms <= now <= row.t_end_ms),
                key=lambda row: abs((row.t_start_ms + row.t_end_ms) / 2 - now),
                default=None,
            )
            if window is None:
                continue
            x1, y1, x2, y2 = (round(v * scale) for v in (box.bbox_x1, box.bbox_y1, box.bbox_x2, box.bbox_y2))
            color = BGR[window.gated_label]
            selected = self.track.get() == key
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if selected else 2)
            tag = f"#{box.track_id} {window.gated_label}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
            top = max(0, y1 - th - 7)
            cv2.rectangle(frame, (x1, top), (x1 + tw + 8, top + th + 7), color, cv2.FILLED)
            cv2.putText(frame, tag, (x1 + 4, top + th + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

    def close(self) -> None:
        if self.busy and not messagebox.askyesno("Đóng ứng dụng", "Video đang được phân tích. Dừng và đóng ứng dụng?"):
            return
        self.stop()
        if self.capture is not None:
            self.capture.release()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    app = VideoDemoApp(root)
    if len(sys.argv) > 1:
        app.load_video(Path(sys.argv[1]))
        if "--reviewed" in sys.argv[2:]:
            app.model_choice.set("Mô hình thử Cao–Thấp (F1 0.518)")
        if "--analyze" in sys.argv[2:]:
            root.after_idle(app.start)
    root.mainloop()


if __name__ == "__main__":
    main()
