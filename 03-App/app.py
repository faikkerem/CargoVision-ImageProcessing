import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk, ImageOps
from pathlib import Path
import sys
import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "02-DamageDetection"

sys.path.insert(0, str(MODEL_DIR))

from predict_v2 import predict_image
from damage_region import detect_damage_region

selected_image_path = None


def show_image(label, image, border_color=None):

    image = image.copy()

    image.thumbnail((330, 240))

    if border_color is not None:

        image = ImageOps.expand(
            image,
            border=4,
            fill=border_color
        )

    photo = ImageTk.PhotoImage(image)

    label.config(image=photo, text="")
    label.image = photo


def clear_image(label, text):

    label.config(image="", text=text)
    label.image = None


def select_image():

    global selected_image_path

    file_path = filedialog.askopenfilename(
        title="Kargo fotoğrafı seç",
        initialdir=str(MODEL_DIR / "test_images"),
        filetypes=[
            ("Görüntü dosyaları", "*.jpg *.jpeg *.png"),
            ("Tüm dosyalar", "*.*")
        ]
    )

    if file_path:

        try:

            with Image.open(file_path) as image:

                show_image(
                    original_label,
                    image.convert("RGB")
                )

            selected_image_path = file_path

            file_label.config(
                text=Path(file_path).name
            )

            clear_image(
                mask_label,
                "Analiz bekleniyor"
            )

            clear_image(
                damage_label,
                "Analiz bekleniyor"
            )

            result_label.config(
                text="Analiz bekleniyor",
                fg="#94a3b8"
            )

            score_label.config(text="")
            healthy_score_label.config(text="")
            info_label.config(text="")

        except Exception as error:

            messagebox.showerror(
                "Hata",
                str(error)
            )


def analyze_image():

    if selected_image_path is None:

        messagebox.showwarning(
            "Uyarı",
            "Önce bir fotoğraf seçmelisiniz!"
        )

        return

    try:

        prediction, damage_score = predict_image(
            selected_image_path
        )

        image = cv2.imread(selected_image_path)

        if image is None:

            raise ValueError("Görüntü okunamadı!")

        original_rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        show_image(
            original_label,
            Image.fromarray(original_rgb)
        )

        if prediction == 1:

            status = "HASARLI KARGO"
            color = "#ef4444"

            result, damage_mask = detect_damage_region(
                image
            )

            result_rgb = cv2.cvtColor(
                result,
                cv2.COLOR_BGR2RGB
            )

            show_image(
                mask_label,
                Image.fromarray(damage_mask)
            )

            show_image(
                damage_label,
                Image.fromarray(result_rgb),
                color
            )

            if np.count_nonzero(damage_mask) > 0:

                info = "Şüpheli bölgeler kırmızıyla işaretlenmiştir."

            else:

                info = "Görüntü işleme ile şüpheli bölge bulunamadı."

        else:

            status = "SAĞLAM KARGO"
            color = "#22c55e"

            clear_image(
                mask_label,
                "Bölge analizi uygulanmadı"
            )

            show_image(
                damage_label,
                Image.fromarray(original_rgb),
                color
            )

            info = "Model sağlam tahmini yaptığı için bölge analizi uygulanmadı."

        result_label.config(
            text=status,
            fg=color
        )

        score_label.config(
            text=f"Hasar tahmin skoru: %{damage_score * 100:.2f}"
        )

        healthy_score_label.config(
            text=f"Sağlam tahmin skoru: %{(1 - damage_score) * 100:.2f}"
        )

        info_label.config(text=info)

    except Exception as error:

        messagebox.showerror(
            "Analiz hatası",
            str(error)
        )


root = tk.Tk()

root.title("CargoVision")
root.geometry("1200x740")
root.configure(bg="#111827")
root.resizable(True, True)

title = tk.Label(
    root,
    text="CARGOVISION",
    font=("Arial", 32, "bold"),
    bg="#111827",
    fg="white"
)

title.pack(pady=(20, 5))

subtitle = tk.Label(
    root,
    text="Akıllı Kargo Hasar Tespit Sistemi",
    font=("Arial", 14),
    bg="#111827",
    fg="#94a3b8"
)

subtitle.pack()

button_frame = tk.Frame(
    root,
    bg="#111827"
)

button_frame.pack(pady=20)

select_button = tk.Button(
    button_frame,
    text="Fotoğraf Seç",
    font=("Arial", 14, "bold"),
    bg="#2563eb",
    fg="white",
    width=16,
    height=2,
    cursor="hand2",
    relief="flat",
    command=select_image
)

select_button.pack(side="left", padx=10)

analyze_button = tk.Button(
    button_frame,
    text="Analiz Et",
    font=("Arial", 14, "bold"),
    bg="#0d9488",
    fg="white",
    width=16,
    height=2,
    cursor="hand2",
    relief="flat",
    command=analyze_image
)

analyze_button.pack(side="left", padx=10)

file_label = tk.Label(
    root,
    text="Henüz fotoğraf seçilmedi",
    font=("Arial", 11),
    bg="#111827",
    fg="#94a3b8"
)

file_label.pack()

images_frame = tk.Frame(
    root,
    bg="#111827"
)

images_frame.pack(pady=15)


def create_image_panel(parent, title_text):

    panel = tk.Frame(
        parent,
        bg="#1f2937",
        width=360,
        height=320
    )

    panel.pack(
        side="left",
        padx=8
    )

    panel.pack_propagate(False)

    heading = tk.Label(
        panel,
        text=title_text,
        font=("Arial", 12, "bold"),
        bg="#1f2937",
        fg="white"
    )

    heading.pack(pady=8)

    label = tk.Label(
        panel,
        text="Görüntü bekleniyor",
        font=("Arial", 11),
        bg="#1f2937",
        fg="#94a3b8"
    )

    label.pack(expand=True)

    return label


original_label = create_image_panel(
    images_frame,
    "Orijinal Görüntü"
)

mask_label = create_image_panel(
    images_frame,
    "Şüpheli Hasar Maskesi"
)

damage_label = create_image_panel(
    images_frame,
    "Bölge Analizi"
)

result_label = tk.Label(
    root,
    text="Analiz bekleniyor",
    font=("Arial", 24, "bold"),
    bg="#111827",
    fg="#94a3b8"
)

result_label.pack(pady=3)

score_label = tk.Label(
    root,
    text="",
    font=("Arial", 15),
    bg="#111827",
    fg="white"
)

score_label.pack()

healthy_score_label = tk.Label(
    root,
    text="",
    font=("Arial", 15),
    bg="#111827",
    fg="white"
)

healthy_score_label.pack()

info_label = tk.Label(
    root,
    text="",
    font=("Arial", 10),
    bg="#111827",
    fg="#94a3b8",
    wraplength=1000
)

info_label.pack(pady=5)

root.mainloop()