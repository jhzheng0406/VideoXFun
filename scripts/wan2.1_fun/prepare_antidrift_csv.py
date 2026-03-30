"""
Convert HumanVid-style CSV to the format expected by ImageVideoControlDataset.

Input columns:  video, prompt, animate_pose_video, animate_face_video
Output columns: file_path, text, control_file_path

Usage:
    python scripts/wan2.1_fun/prepare_antidrift_csv.py \
        --input  /path/to/humanvid.csv \
        --output data/antidrift_train.csv
"""
import argparse
import csv

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  required=True, help="Input CSV path")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument(
        "--control", default="pose",
        choices=["pose", "face"],
        help="Which control signal to use (default: pose)"
    )
    args = parser.parse_args()

    control_col = "animate_pose_video" if args.control == "pose" else "animate_face_video"

    with open(args.input, newline="") as f_in, \
         open(args.output, "w", newline="") as f_out:

        reader = csv.DictReader(f_in)
        writer = csv.DictWriter(f_out, fieldnames=["file_path", "text", "control_file_path", "type"])
        writer.writeheader()

        skipped = 0
        written = 0
        for row in reader:
            video   = row.get("video", "").strip()
            text    = row.get("prompt", "").strip()
            control = row.get(control_col, "").strip()

            if not video or not control:
                skipped += 1
                continue

            writer.writerow({
                "file_path":         video,
                "text":              text,
                "control_file_path": control,
                "type":              "video",
            })
            written += 1

    print(f"Done. Written: {written}, Skipped (empty path): {skipped}")
    print(f"Output: {args.output}")

if __name__ == "__main__":
    main()
