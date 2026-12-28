
from pathlib import Path

import cv2
import numpy as np
import torch

from fight_resnet_lstm import FightResNetLSTM

ROOT = Path(r"E:\Projects\dataset\5")
CHECKPOINT = Path("models/fight_resnet_lstm_finetuned.pth")
OUTPUT = Path("models/misclassified_resnet_finetuned")

SEQUENCE_LENGTH = 16
IMAGE_SIZE = 128
WINDOWS = 5

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

VIDEOS = {
    # Normal videos incorrectly classified as violence
    "football_crowds__Brisbane_Lions_vs_Melbourne_Demons_The_Gabba__StudyinBrisbane__Y.avi": 0,
    "football_crowds_cheering__Ghana_stars_in_heroes_reception__NTVKenya__RXQA-gagvKI.avi": 0,
    "football_crowds_cheering__mu_beats_ku_victory_celebration__brennanhobart__q7ANQ6HCRIU.avi": 0,
    "football_crowds_cheering__Sandy_Creek_High_School_Football__cartmanspeedzone__jpX-DHradPo.avi": 0,

    # Actual violence incorrectly classified as non-violence
    "fans_violence__Hardcore_Supporter_Fight_Extreme_Violence_Final_Four_Volley_Praha__javierulf__jzmiAbjN6Mw.avi": 1,
    "football_violence__Football_Hooligans_Manchester_City_v_Manchester_United_1989__foothool__ISt-Ir7bb3Y.avi": 1,
    "Hooligans_violence__Torcida_do_Flamengo_x_PM_na_Final_da_Copa_do_Brasil__craigrj__kK.avi": 1,
    "football_violence__Football_Factory_PV_by_Daryl_T_Fave_Films_Clips__LogicBomb777__vnwttRPHdnw.avi": 1,
    "football_violence__Footballs_Blood_Sport_prt_1__Tramppercy__WSCF2iLuRyk.avi": 1,
    "Hooligans_violence__Football_Hooligans_Germany_v_Poland_Euro_2008__MorningGlory1997__gtaGluIXEaU.avi": 1,

    # Corrected by fine-tuning: useful comparison examples
    "football_crowds__2008_Penn_State_Football_Crowd_Pump_Up_Video__rmcmillen50__rQB1R.avi": 0,
    "football_crowds_cheering__Human_LCD_Close_Up_Video_SOUTH_KOREA__rnqhdtnr__7Jgkm2pdWgY.avi": 0,
    "football_crowds_cheering__LIVE_SQUAD_Morgan_State_University_Band_Pep_Club__DShock17__2x96.avi": 0,
    "football_crowds_cheering__Penn_State_Crowd__mam1042__-yp5n8JJ-zA.avi": 0,
    "Hooligans_violence__Hooligans_violence__BRANNIK_football_violence__KD666999__YTqe4xf5o6U.avi": 1,
}


def load_video_frames(path):
    cap = cv2.VideoCapture(str(path))
    frames = []

    while True:
        success, frame = cap.read()
        if not success:
            break
        frames.append(frame)

    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    return frames, fps


def preprocess_window(frames):
    processed = []

    for frame in frames:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(
            rgb,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_AREA
        )
        processed.append(rgb.astype(np.float32) / 255.0)

    array = np.asarray(processed, dtype=np.float32)
    array = (array - MEAN) / STD

    tensor = torch.from_numpy(array)
    tensor = tensor.permute(0, 3, 1, 2)
    return tensor.unsqueeze(0).to(DEVICE)


def inspect_video(model, path, actual_label):
    frames, fps = load_video_frames(path)

    if len(frames) < SEQUENCE_LENGTH:
        print("SKIPPED - insufficient frames:", path.name)
        return

    max_start = len(frames) - SEQUENCE_LENGTH

    starts = np.linspace(
        0,
        max_start,
        num=min(WINDOWS, max_start + 1),
        dtype=int
    )

    video_output = OUTPUT / path.stem
    video_output.mkdir(parents=True, exist_ok=True)

    probabilities = []

    print("\n" + "=" * 70)
    print("VIDEO:", path.name)
    print("ACTUAL:", "VIOLENCE" if actual_label else "NON-VIOLENCE")
    print("TOTAL FRAMES:", len(frames))

    for number, start in enumerate(starts, 1):
        selected = frames[start:start + SEQUENCE_LENGTH]
        tensor = preprocess_window(selected)

        with torch.no_grad():
            with torch.amp.autocast(
                device_type=DEVICE.type,
                enabled=DEVICE.type == "cuda"
            ):
                logits = model(tensor)
                probability = torch.softmax(logits, dim=1)[0, 1].item()

        probabilities.append(probability)

        middle_index = start + SEQUENCE_LENGTH // 2
        middle_frame = frames[middle_index].copy()

        timestamp = middle_index / fps if fps > 0 else 0

        label = (
            f"Window {number} | "
            f"Violence {probability:.3f} | "
            f"{timestamp:.1f}s"
        )

        cv2.putText(
            middle_frame,
            label,
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        output_file = video_output / f"window_{number}.jpg"
        cv2.imwrite(str(output_file), middle_frame)

        print(
            f"Window {number}: "
            f"start={start}, "
            f"time={timestamp:.2f}s, "
            f"violence probability={probability:.6f}"
        )

    average = float(np.mean(probabilities))

    print("AVERAGE VIOLENCE PROBABILITY:", round(average, 6))
    print("FINAL PREDICTION:", "VIOLENCE" if average >= 0.5 else "NON-VIOLENCE")
    print("SAVED TO:", video_output)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    model = FightResNetLSTM().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Device:", DEVICE)
    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    print("Checkpoint epoch:", checkpoint["epoch"])
    
    found = 0

    for filename, actual_label in VIDEOS.items():
        path = None

        for category in ["NonViolence", "Violence"]:
            candidate = ROOT / category / filename
            if candidate.exists():
                path = candidate
                break

        if path is None:
            print("\nFILE NOT FOUND:", filename)
            continue

        inspect_video(model, path, actual_label)
        found += 1

    print("\nINSPECTION COMPLETE")
    print("Videos found:", found)
    print("Output folder:", OUTPUT.resolve())


if __name__ == "__main__":
    main()
