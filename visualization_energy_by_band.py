import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import librosa
import matplotlib.patches as patches
# =====================================================
# SETTINGS
# =====================================================

sr_target = 48000
start_time = 3
end_time = 8

# visualization band (ONLY DISPLAY)
f_min_plot = 5400 #5400
f_max_plot = 6000 #6000

# normalization band (FULL ENERGY BASE)
f_min_norm = 3000
f_max_norm = 10000

materials = ["hard", "soft"]
speeds = [1000, 1500, 2000, 2500, 3000]
needles = ["normal", "blunt"]

output_dir = "results_stft_final_norm_paper_test"
os.makedirs(output_dir, exist_ok=True)

n_fft = 2048
hop_length = 512


# =====================================================
# PARSER
# =====================================================

def parse_filename(filepath):
    name = os.path.basename(filepath).replace(".wav", "")
    parts = name.split("_")

    needle = parts[3]
    material = parts[4]
    speed = int(parts[5])
    repeat = int(parts[6])

    return needle, material, speed, repeat


# =====================================================
# STFT (RAW POWER)
# =====================================================

def compute_stft(file_path):

    y, sr = librosa.load(file_path, sr=sr_target, mono=True)

    y = y[int(start_time*sr):int(end_time*sr)]

    S = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    S_power = np.abs(S) ** 2

    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    times = librosa.frames_to_time(
        np.arange(S.shape[1]),
        sr=sr,
        hop_length=hop_length
    )

    return S_power, freqs, times


# =====================================================
# NORMALIZATION (3000–10000 Hz ENERGY)
# =====================================================

def normalize_by_band(S_power, freqs):

    mask = (freqs >= f_min_norm) & (freqs <= f_max_norm)

    band_energy = np.sum(S_power[mask, :], axis=0, keepdims=True)

    # normalize each time frame
    S_norm = S_power / (band_energy + 1e-12)
    

    return S_norm

def compute_band_energy(S_power, freqs):

    mask_feat = (freqs >= 5500) & (freqs <= 5900)

    energy = np.sum(S_power[mask_feat, :])

    return energy

# =====================================================
# STORAGE
# =====================================================

data = {}

for m in materials:
    for s in speeds:
        for n in needles:
            data[(m, s, n)] = []


# =====================================================
# LOAD FILES
# =====================================================

files = glob.glob("*.wav")

for f in files:

    try:
        needle, material, speed, repeat = parse_filename(f)
        
        S_power, freqs, times = compute_stft(f)

        S_norm = normalize_by_band(S_power, freqs) #normalization
        #S_norm = S_power

        energy_5500_5900 = compute_band_energy(S_power, freqs)

        data[(material, speed, needle)].append((S_norm, energy_5500_5900))

    except Exception as e:
        print("skip:", f, e)


# =====================================================
# FREQUENCY MASK (VISUALIZATION ONLY)
# =====================================================

freq_mask = (freqs >= f_min_plot) & (freqs <= f_max_plot)
freqs_plot = freqs[freq_mask]


all_values = []

for key in data:
    for item in data[key]:
        S_norm = item[0] if isinstance(item, tuple) else item
        all_values.append(S_norm[freq_mask, :])

all_values = np.concatenate([v.flatten() for v in all_values])

vmin = np.percentile(all_values, 5)
vmax = np.percentile(all_values, 99)


# =====================================================
# FIGURE (20 SUBPLOTS)
# =====================================================

fig, axes = plt.subplots(
    len(materials) * len(needles),
    len(speeds),
    figsize=(22, 10),
    sharex=True,
    sharey=True
)

row_map = {
    ("hard", "normal"): 0,
    ("hard", "blunt"): 1,
    ("soft", "normal"): 2,
    ("soft", "blunt"): 3
}

im = None

for material in materials:
    for needle in needles:

        row = row_map[(material, needle)]

        for col, speed in enumerate(speeds):

            ax = axes[row, col]
            group = data[(material, speed, needle)]

            if len(group) == 0:
                ax.set_title(f"{material} | {speed} | {needle}\nNo Data")
                continue

            # mean spectrogram
            S_mean = np.mean([g[0] for g in group], axis=0)
            energy_mean = np.mean([g[1] for g in group])

            # frequency crop (ONLY VISUAL)
            S_mean = S_mean[freq_mask, :]

            im = ax.imshow(
                S_mean,
                origin="lower",
                aspect="auto",
                extent=[
                    times[0],
                    times[-1],
                    freqs_plot[0],
                    freqs_plot[-1]
                ],
                cmap="magma",
                vmin=vmin,
                vmax=vmax
            )

            ax.set_title(
                f"{material.upper()} | {speed} | {needle}\n"
                f"Band Energy = {energy_mean:.4e}"
            )

            if row == 3:
                ax.set_xlabel("Time (s)")
            if col == 0:
                ax.set_ylabel("Frequency (Hz)")


# =====================================================
# COLORBAR
# =====================================================

cbar = fig.colorbar(im, ax=axes, shrink=0.8)
cbar.set_label("Normalized Power (3000–10000 Hz)")

plt.suptitle(
    "STFT Spectrogram (Normalized by 3000–10000 Hz Energy)\nZoom: 5500–5900 Hz",
    fontsize=16
)

plt.tight_layout(rect=[0, 0, 0.95, 0.95])


# =====================================================
# SAVE
# =====================================================

out_png = os.path.join(output_dir, "stft_final.png")
out_pdf = os.path.join(output_dir, "stft_final.pdf")

plt.savefig(out_png, dpi=300, bbox_inches="tight")
plt.savefig(out_pdf, bbox_inches="tight")

print("Saved:", out_png)
print("Saved:", out_pdf)

plt.show()

scenario_dir = os.path.join(output_dir, "scenarios")
os.makedirs(scenario_dir, exist_ok=True)

for material in materials:
    for speed in speeds:

        fig, axes = plt.subplots(
            1, 2,
            figsize=(10, 4),
            sharex=True,
            sharey=True
        )

        for idx, needle in enumerate(["normal", "blunt"]):

            ax = axes[idx]
            group = data[(material, speed, needle)]

            if len(group) == 0:
                ax.set_title(f"{needle}\nNo Data")
                continue

            # mean spectrogram
            S_mean = np.mean([g[0] for g in group], axis=0)

            # frequency crop
            S_mean = S_mean[freq_mask, :]

            im = ax.imshow(
                S_mean,
                origin="lower",
                aspect="auto",
                extent=[
                    times[0],
                    times[-1],
                    freqs_plot[0],
                    freqs_plot[-1]
                ],
                cmap="magma",
                vmin=vmin,
                vmax=vmax   # IMPORTANT: global scale 유지
            )


            ax.set_title(needle.upper())

            ax.set_xlabel("Time (s)")
            if idx == 0:
                ax.set_ylabel("Frequency (Hz)")
            '''
            rect = patches.Rectangle(
                (times[0], 5500),              # (x 시작, y 시작)
                times[-1] - times[0],         # width (전체 time)
                5900 - 5500,                  # height (frequency band)
                linewidth=2,
                edgecolor="red",
                facecolor="none"
            )

            ax.add_patch(rect)
            '''
        plt.tight_layout(rect=[0, 0, 1, 0.92])

        save_path_png = os.path.join(
            scenario_dir,
            f"{material}_{speed}.png"
        )

        save_path_pdf = os.path.join(
            scenario_dir,
            f"{material}_{speed}.pdf"
        )

        plt.savefig(save_path_png, dpi=300, bbox_inches="tight")
        plt.savefig(save_path_pdf, bbox_inches="tight")

        plt.close()

        print("Saved:", save_path_png)