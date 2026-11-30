import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import librosa

# =====================================================
# SETTINGS
# =====================================================

sr_target = 48000

start_time = 3
end_time = 8

f_min = 3000
f_max = 10000
bin_size = 100

freq_bins = np.arange(f_min, f_max, bin_size)

target_band = (5500, 5900)

materials = ["hard", "soft"]
speeds = [1000, 1500, 2000, 2500, 3000]

output_dir = "results_band_energy_for paper"
os.makedirs(output_dir, exist_ok=True)

# =====================================================
# FEATURE EXTRACTION
# =====================================================

def band_energy_curve(file_path):

    y, sr = librosa.load(
        file_path,
        sr=sr_target,
        mono=True
    )

    start_sample = int(start_time * sr)
    end_sample = int(end_time * sr)

    segment = y[start_sample:end_sample]

    S = np.abs(np.fft.rfft(segment)) ** 2
    freqs = np.fft.rfftfreq(len(segment), d=1/sr)

    energies = []

    for f in freq_bins:

        idx = np.where((freqs >= f - bin_size/2) &(freqs <  f + bin_size/2))[0]
        energies.append(np.sum(S[idx]))

    energies = np.array(energies)

    energies = energies / (np.sum(energies) + 1e-12)

    band_idx = np.where(
        (freq_bins >= target_band[0]) &
        (freq_bins < target_band[1])
    )[0]

    band_ratio = np.sum(energies[band_idx])

    return energies, band_ratio

# =====================================================
# FILENAME PARSER
# audio_esp2_260528_blunt_hard_1000_1.wav
# =====================================================

def parse_filename(filepath):

    filename = os.path.basename(filepath)
    filename = filename.replace(".wav", "")

    parts = filename.split("_")

    needle = parts[3]       # blunt / normal
    material = parts[4]     # hard / soft
    speed = int(parts[5])   # 1000~3000
    repeat = int(parts[6])  # 1~5

    return needle, material, speed, repeat

# =====================================================
# DATA STORAGE
# =====================================================

data = {}

for material in materials:
    for speed in speeds:

        data[(material, speed)] = {
            "normal": [],
            "blunt": [],
            "normal_ratio": [],
            "blunt_ratio": []
        }

# =====================================================
# LOAD FILES
# =====================================================

all_files = sorted(glob.glob("*.wav"))

print(f"\nFound {len(all_files)} wav files\n")

for file_path in all_files:

    try:

        needle, material, speed, repeat = parse_filename(file_path)

        curve, ratio = band_energy_curve(file_path)

        data[(material, speed)][needle].append(curve)
        data[(material, speed)][f"{needle}_ratio"].append(ratio)

        print(
            f"{os.path.basename(file_path)}"
            f" | {needle}"
            f" | {material}"
            f" | {speed}"
            f" | ratio={ratio:.5f}"
        )

    except Exception as e:

        print(f"Skipped: {file_path}")
        print(e)

# =====================================================
# SUMMARY CSV
# =====================================================

summary_rows = []

for material in materials:
    for speed in speeds:

        group = data[(material, speed)]

        if (
            len(group["normal"]) == 0 or
            len(group["blunt"]) == 0
        ):
            continue

        normal_mean = np.mean(group["normal_ratio"])
        blunt_mean = np.mean(group["blunt_ratio"])

        summary_rows.append({
            "material": material,
            "speed": speed,
            "normal_ratio_mean": normal_mean,
            "normal_ratio_std": np.std(group["normal_ratio"]),
            "blunt_ratio_mean": blunt_mean,
            "blunt_ratio_std": np.std(group["blunt_ratio"]),
            "difference": blunt_mean - normal_mean
        })

summary_df = pd.DataFrame(summary_rows)

summary_csv = os.path.join(
    output_dir,
    "target_band_ratio_summary.csv"
)

summary_df.to_csv(
    summary_csv,
    index=False
)

print(f"\nSaved: {summary_csv}")

# =====================================================
# INDIVIDUAL SCENARIO PLOTS
# =====================================================

for material in materials:

    for speed in speeds:

        group = data[(material, speed)]

        if (
            len(group["normal"]) == 0 or
            len(group["blunt"]) == 0
        ):
            continue

        plt.figure(figsize=(10, 6))

        # --------------------------------
        # NORMAL TRIALS
        # --------------------------------

        for curve in group["normal"]:

            plt.plot(
                freq_bins,
                curve,
                color="gray",
                alpha=0.35,
                linestyle="-"
            )
        # --------------------------------
        # BLUNT TRIALS
        # --------------------------------

        for curve in group["blunt"]:

            plt.plot(
                freq_bins,
                curve,
                color="black",
                alpha=0.35,
                linestyle="--"
            )

        # --------------------------------
        # AVERAGE CURVES
        # --------------------------------

        normal_avg = np.mean(
            group["normal"],
            axis=0
        )

        blunt_avg = np.mean(
            group["blunt"],
            axis=0
        )

        plt.plot(
            freq_bins,
            normal_avg,
            color="dimgray",
            linewidth=2.5,
            linestyle="-",
            label="Normal Mean"
        )

        plt.plot(
            freq_bins,
            blunt_avg,
            color="black",
            linewidth=2.5,
            linestyle="--",
            label="Blunt Mean"
        )

        # --------------------------------
        # BAND INFORMATION
        # --------------------------------

        normal_ratio = np.mean(
            group["normal_ratio"]
        )

        blunt_ratio = np.mean(
            group["blunt_ratio"]
        )

        diff = blunt_ratio - normal_ratio

        plt.axvspan(
            target_band[0],
            target_band[1],
            color="red",
            alpha=0.12
        )

        plt.xlabel("Frequency (Hz)")
        plt.ylabel("Normalized Energy")

        plt.title(
            f"{material.upper()} | {speed} spm\n"
            f"Target Band {target_band[0]}-{target_band[1]} Hz\n"
            f"Normal={normal_ratio:.4f}   "
            f"Blunt={blunt_ratio:.4f}   "
            f"Diff={diff:+.4f}"
        )

        plt.grid(True)
        plt.legend()

        plt.tight_layout()

        save_path = os.path.join(
            output_dir,
            f"{material}_{speed}.png"
        )

        plt.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(f"Saved: {save_path}")

# =====================================================
# OVERALL COMPARISON PLOT
# =====================================================

fig, axes = plt.subplots(
    2,
    5,
    figsize=(24, 8),
    sharex=True,
    sharey=True
)

for row, material in enumerate(materials):

    for col, speed in enumerate(speeds):

        ax = axes[row, col]

        group = data[(material, speed)]

        if (
            len(group["normal"]) == 0 or
            len(group["blunt"]) == 0
        ):

            ax.set_title(
                f"{material} | {speed}\nNo Data"
            )

            continue

        normal_avg = np.mean(
            group["normal"],
            axis=0
        )

        blunt_avg = np.mean(
            group["blunt"],
            axis=0
        )

        normal_ratio = np.mean(
            group["normal_ratio"]
        )

        blunt_ratio = np.mean(
            group["blunt_ratio"]
        )

        ax.plot(
            freq_bins,
            normal_avg,
            color="blue",
            linewidth=2,
            label="Normal"
        )

        ax.plot(
            freq_bins,
            blunt_avg,
            color="red",
            linewidth=2,
            label="Blunt"
        )

        ax.axvspan(
            target_band[0],
            target_band[1],
            alpha=0.15
        )

        ax.set_title(
            f"{material.upper()} | {speed}\n"
            f"N={normal_ratio:.4f} "
            f"B={blunt_ratio:.4f}"
        )

        ax.grid(True)

        if row == 1:
            ax.set_xlabel("Frequency (Hz)")

        if col == 0:
            ax.set_ylabel("Normalized Energy")

handles, labels = axes[0,0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=2
)

plt.suptitle(
    f"Average Comparison\n"
    f"Target Band = {target_band[0]}-{target_band[1]} Hz",
    fontsize=16
)

plt.tight_layout(rect=[0, 0, 1, 0.93])

overall_png = os.path.join(
    output_dir,
    "overall_comparison.png"
)

overall_pdf = os.path.join(
    output_dir,
    "overall_comparison.pdf"
)

plt.savefig(
    overall_png,
    dpi=300,
    bbox_inches="tight"
)

plt.savefig(
    overall_pdf,
    bbox_inches="tight"
)

print(f"Saved: {overall_png}")
print(f"Saved: {overall_pdf}")

plt.show()