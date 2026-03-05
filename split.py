import os
import shutil
import random
from collections import defaultdict

# ================= CONFIG =================
SOURCE_ROOT = "test_data"          # your current dataset
DEST_ROOT   = "data_spk"       # new speaker-independent dataset

SPLIT_RATIO = {
    "train": 0.7,
    "val":   0.15,
    "test":  0.15
}

CLASSES = ["No_Stroke", "Mild_Stroke", "Moderate_Stroke"]
RANDOM_SEED = 42
# =========================================

random.seed(RANDOM_SEED)


def get_speaker_id(filename):
    # Example: TL046F0T314N03a0.wav → TL046
    return filename[:5]


def collect_speakers():
    speakers = defaultdict(lambda: defaultdict(list))

    for fold in os.listdir(SOURCE_ROOT):
        fold_path = os.path.join(SOURCE_ROOT, fold)
        if not os.path.isdir(fold_path):
            continue

        for split in ["Train", "Validation", "Test"]:
            split_path = os.path.join(fold_path, split)
            if not os.path.exists(split_path):
                continue

            for cls in CLASSES:
                cls_path = os.path.join(split_path, cls)
                if not os.path.exists(cls_path):
                    continue

                for f in os.listdir(cls_path):
                    if f.endswith(".wav"):
                        spk = get_speaker_id(f)
                        speakers[spk][cls].append(
                            os.path.join(cls_path, f)
                        )

    return speakers


def split_speakers(speakers):
    speaker_ids = list(speakers.keys())
    random.shuffle(speaker_ids)

    n = len(speaker_ids)
    n_train = int(n * SPLIT_RATIO["train"])
    n_val   = int(n * SPLIT_RATIO["val"])

    train_spk = speaker_ids[:n_train]
    val_spk   = speaker_ids[n_train:n_train + n_val]
    test_spk  = speaker_ids[n_train + n_val:]

    return {
        "Train": train_spk,
        "Validation": val_spk,
        "Test": test_spk
    }


def make_dirs():
    for split in ["Train", "Validation", "Test"]:
        for cls in CLASSES:
            os.makedirs(os.path.join(DEST_ROOT, split, cls), exist_ok=True)


def copy_files(speakers, split_map):
    for split, spk_list in split_map.items():
        for spk in spk_list:
            for cls, files in speakers[spk].items():
                for src in files:
                    dst = os.path.join(
                        DEST_ROOT,
                        split,
                        cls,
                        os.path.basename(src)
                    )
                    shutil.copy2(src, dst)


def main():
    print("🔹 Collecting speakers...")
    speakers = collect_speakers()
    print(f"Total speakers: {len(speakers)}")

    print("🔹 Creating speaker-independent split...")
    split_map = split_speakers(speakers)

    for k, v in split_map.items():
        print(f"{k}: {len(v)} speakers")

    print("🔹 Creating directories...")
    make_dirs()

    print("🔹 Copying files...")
    copy_files(speakers, split_map)

    print("\n✅ DONE: Speaker-independent dataset created at:", DEST_ROOT)


if __name__ == "__main__":
    main()
