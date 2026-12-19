"""Manual bounding-box review for locally harvested images."""
import json
from pathlib import Path
from queue import Empty, Queue
import sqlite3
import threading
import tkinter as tk
from tkinter import messagebox, ttk

from PIL import Image, ImageTk

from farmbot.learning import export_dataset
from farmbot.storage import FarmbotStorage


def open_review(root: tk.Tk, storage: FarmbotStorage) -> None:
    directory = storage.dataset_dir.resolve()
    paths = sorted(path for path in directory.glob("sample_*.png")
                   if path.is_file() and path.resolve().parent == directory)
    if not paths:
        messagebox.showinfo("Örnek inceleme", "İncelenecek görüntü yok.", parent=root)
        return

    reviews = {row["sample"]: json.loads(row["boxes"]) for row in storage.dataset_reviews()}
    drafts = {}
    index = next((i for i, path in enumerate(paths) if path.name not in reviews), 0)
    top = tk.Toplevel(root)
    canvas = tk.Canvas(top, highlightthickness=0, takefocus=True)
    canvas.pack()
    progress = tk.StringVar(top)
    ttk.Label(top, textvariable=progress).pack(fill="x", padx=8)
    controls = ttk.Frame(top, padding=8)
    controls.pack(fill="x")
    label = tk.StringVar(top, "Metin")
    state = tk.StringVar(top)
    ttk.Label(controls, text="Metin adı").pack(side="left")
    ttk.Entry(controls, textvariable=label, width=21).pack(side="left", padx=4)
    ttk.Label(top, textvariable=state, wraplength=820).pack(fill="x", padx=8, pady=4)
    start = None
    width = height = shown_width = shown_height = 1

    def boxes():
        name = paths[index].name
        return drafts.setdefault(name, list(reviews.get(name, ())))

    def draw_boxes() -> None:
        canvas.delete("box")
        for name, x1, y1, x2, y2 in boxes():
            x1, x2 = x1 * shown_width / width, x2 * shown_width / width
            y1, y2 = y1 * shown_height / height, y2 * shown_height / height
            canvas.create_rectangle(x1, y1, x2, y2, outline="#40ff8a", width=2, tags="box")
            canvas.create_text(x1, y1, anchor="sw", text=name, fill="#40ff8a", tags="box")

    def show(next_index: int) -> None:
        nonlocal index, width, height, shown_width, shown_height, start
        path = paths[next_index]
        index = next_index
        start = None
        canvas.delete("all")
        top.title(f"Örnek inceleme — {path.name}")
        status = "Onaylı" if path.name in reviews else "Onay bekliyor"
        progress.set(f"{index + 1}/{len(paths)} · {status} · {sum(p.name in reviews for p in paths)} onaylı")
        try:
            with Image.open(path) as original:
                image = original.convert("RGB")
        except OSError as exc:
            state.set(f"Görüntü okunamadı. Sonraki örneğe geçebilirsin. {exc}")
            canvas.image = None
            return
        width, height = image.size
        image.thumbnail((min(1150, top.winfo_screenwidth() - 80),
                         min(700, top.winfo_screenheight() - 170)))
        shown_width, shown_height = image.size
        photo = ImageTk.PhotoImage(image, master=top)
        canvas.configure(width=shown_width, height=shown_height)
        canvas.create_image(0, 0, anchor="nw", image=photo)
        canvas.image = photo
        draw_boxes()
        state.set("Taşları sürükleyerek kutula · Enter onayla ve ilerle · Page Up / Page Down gezin")

    def move(step: int) -> None:
        show((index + step) % len(paths))

    def press(event: tk.Event) -> None:
        nonlocal start
        if canvas.image is not None:
            canvas.focus_set()
            start = (event.x, event.y)

    def preview(event: tk.Event) -> None:
        canvas.delete("preview")
        if start is not None:
            canvas.create_rectangle(*start, event.x, event.y, outline="#ffdb35", tags="preview")

    def release(event: tk.Event) -> None:
        nonlocal start
        if start is None:
            return
        origin, start = start, None
        canvas.delete("preview")
        name = label.get().strip()
        if not name:
            state.set("Önce Metin adını yaz.")
            return
        x1, x2 = sorted(max(0, min(shown_width, x)) for x in (origin[0], event.x))
        y1, y2 = sorted(max(0, min(shown_height, y)) for y in (origin[1], event.y))
        if min(x2 - x1, y2 - y1) < 3:
            return
        boxes().append((name, round(x1 * width / shown_width), round(y1 * height / shown_height),
                        round(x2 * width / shown_width), round(y2 * height / shown_height)))
        draw_boxes()
        state.set(f"{len(boxes())} kutu · Onaylayıp ilerlemek için Enter")

    def save(negative: bool = False) -> None:
        if canvas.image is None:
            return
        if bool(boxes()) == negative:
            state.set("Önce kutuları temizle." if negative else "Onaylamak için en az bir kutu çiz.")
            return
        name = paths[index].name
        try:
            storage.review_dataset_sample(name, boxes())
        except (OSError, ValueError, sqlite3.Error) as exc:
            state.set(str(exc))
            return
        reviews[name] = list(boxes())
        for step in range(1, len(paths)):
            next_index = (index + step) % len(paths)
            if paths[next_index].name not in reviews:
                show(next_index)
                return
        show(index)
        state.set("İnsan onayı kaydedildi. Listedeki tüm görüntüler onaylı.")

    def undo() -> None:
        if boxes():
            boxes().pop()
            draw_boxes()

    def clear() -> None:
        boxes().clear()
        draw_boxes()

    def close() -> None:
        unsaved = any(list(map(tuple, draft)) != list(map(tuple, reviews.get(name, ())))
                      for name, draft in drafts.items())
        if not unsaved or messagebox.askokcancel(
            "Onaylanmamış kutular", "Onaylanmamış değişiklikler var. Pencere kapatılsın mı?", parent=top
        ):
            top.destroy()

    canvas.bind("<ButtonPress-1>", press)
    canvas.bind("<B1-Motion>", preview)
    canvas.bind("<ButtonRelease-1>", release)
    top.bind("<Prior>", lambda _event: move(-1))
    top.bind("<Next>", lambda _event: move(1))
    top.bind("<Return>", lambda _event: save())
    top.bind("<Control-n>", lambda _event: save(True))
    canvas.bind("<Control-z>", lambda _event: undo())
    canvas.bind("<Delete>", lambda _event: clear())
    top.protocol("WM_DELETE_WINDOW", close)
    for text, command in (
        ("Önceki", lambda: move(-1)), ("Sonraki", lambda: move(1)),
        ("Son kutuyu sil", undo), ("Temizle", clear),
        ("Onayla ve ilerle", save), ("Metin yok ve ilerle", lambda: save(True)),
    ):
        ttk.Button(controls, text=text, command=command).pack(side="left", padx=3)
    show(index)


def export_from_gui(root: tk.Tk, storage: FarmbotStorage, button: ttk.Button) -> None:
    result: Queue[Path | Exception] = Queue(maxsize=1)
    button.state(["disabled"])

    def work() -> None:
        try:
            result.put(export_dataset(storage))
        except Exception as exc:
            result.put(exc)

    def poll() -> None:
        try:
            outcome = result.get_nowait()
        except Empty:
            root.after(100, poll)
            return
        button.state(["!disabled"])
        if isinstance(outcome, Exception):
            messagebox.showerror("Veri seti", str(outcome), parent=root)
        else:
            messagebox.showinfo("Veri seti sürümü", str(outcome), parent=root)

    threading.Thread(target=work, name="farmbot-dataset-export", daemon=True).start()
    root.after(100, poll)
