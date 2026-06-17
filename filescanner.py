import os
import numpy as np
import librosa
import shutil
import difflib
import concurrent.futures

# Define your threshold for acceptable high-frequency energy.
HIGH_FREQ_THRESHOLD = 0.00001  # 1% of total energy

def analyze_file(filepath, high_freq_cutoff=16000):
    """
    Loads an audio file and computes the ratio of energy above a certain frequency.

    Parameters:
        filepath (str): Path to the MP3 file.
        high_freq_cutoff (float): Frequency above which to measure energy.

    Returns:
        tuple: (filename, ratio) where ratio is the fraction of energy above high_freq_cutoff.
               If an error occurs, returns (filename, None).
    """
    filename = os.path.basename(filepath)
    try:
        # Load the audio file; sr=None keeps the native sample rate.
        y, sr = librosa.load(filepath, sr=None, mono=True, offset=30, duration=60)
    except Exception as e:
        print(f"Error loading {filename}: {e}")
        return filename, None

    # Compute the FFT
    Y = np.fft.rfft(y)
    freqs = np.fft.rfftfreq(len(y), d=1. / sr)

    # Select frequency components above the cutoff (16 kHz).
    mask = freqs > high_freq_cutoff

    total_energy = np.sum(np.abs(Y)**2)
    high_energy = np.sum(np.abs(Y[mask])**2)

    if total_energy == 0:
        return filename, 0

    ratio = high_energy / total_energy
    return filename, ratio

def main():
    # Input folders from the user.
    source_folder = input("Enter the path for the folder containing your MP3 files: ").strip()
    replacement_folder = input("Enter the path for the folder containing the replacement MP3 files: ").strip()

    if not os.path.isdir(source_folder):
        print("The source folder does not exist or is not a directory.")
        return
    if not os.path.isdir(replacement_folder):
        print("The replacement folder does not exist or is not a directory.")
        return

    # Gather all MP3 file paths
    files_to_analyze = [
        os.path.join(source_folder, filename)
        for filename in os.listdir(source_folder)
        if filename.lower().endswith(".mp3")
    ]

    if not files_to_analyze:
        print("No MP3 files found in the source folder.")
        return

    print("\nAnalyzing MP3 files in parallel...")

    bad_files = []

    # Use a ProcessPoolExecutor to analyze files concurrently.
    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as executor:
        # Submit all tasks
        future_to_file = {executor.submit(analyze_file, filepath): filepath for filepath in files_to_analyze}

        # Process completed tasks as they finish.
        for future in concurrent.futures.as_completed(future_to_file):
            filename, ratio = future.result()
            if ratio is None:
                # Skip files that couldn't be processed.
                continue
            eval = "bad" if ratio < HIGH_FREQ_THRESHOLD else "good"
            print(f"{filename}: High-frequency energy ratio = {ratio:.4f}, {eval}")
            if ratio < HIGH_FREQ_THRESHOLD:
                bad_files.append(filename)

    if not bad_files:
        print("\nNo files were detected as having a low high-frequency response.")
        return

    # Display the list of files marked as low quality.
    print("\nThe following files have been detected as 'bad quality' (insufficient frequencies above 16 kHz):")
    for f in bad_files:
        print(f" - {f}")

    # Ask user for confirmation before replacing the files.
    confirm = input("\nDo you want to replace these files with better ones from the replacement folder? (yes/no): ").strip().lower()
    if confirm not in ("yes", "y"):
        print("Operation cancelled by user.")
        return

    # Gather the list of replacement candidates from the replacement folder.
    replacement_candidates = [
        filename for filename in os.listdir(replacement_folder)
        if filename.lower().endswith(".mp3")
    ]

    # Process file replacement.
    for filename in bad_files:
        source_file = os.path.join(source_folder, filename)
        replacement_file = os.path.join(replacement_folder, filename)

        if os.path.exists(replacement_file):
            # Exact match found: perform replacement.
            try:
                shutil.copy(replacement_file, source_file)
                print(f"Replaced: {filename}")
            except Exception as e:
                print(f"Error replacing {filename}: {e}")
        else:
            # No exact match found. Look for the closest match.
            # difflib.get_close_matches returns a list sorted by similarity.
            matches = difflib.get_close_matches(filename, replacement_candidates, n=1, cutoff=0.0)
            if matches:
                candidate = matches[0]
                print(f"No exact match for '{filename}'. Closest match found: '{candidate}'.")
                use_candidate = input("Do you want to use this file as a replacement? (yes/no): ").strip().lower()
                if use_candidate in ("yes", "y"):
                    candidate_path = os.path.join(replacement_folder, candidate)
                    try:
                        shutil.copy(candidate_path, source_file)
                        print(f"Replaced: {filename} with {candidate}")
                    except Exception as e:
                        print(f"Error replacing {filename} with {candidate}: {e}")
                else:
                    print(f"Skipping replacement for {filename}.")
            else:
                print(f"No similar replacement file found for '{filename}'.")

    print("\nReplacement complete.")

if __name__ == "__main__":
    main()
