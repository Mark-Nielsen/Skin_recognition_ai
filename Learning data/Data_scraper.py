
import os
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE_URL = "https://disfile.dispattern.com"

CATEGORY = "WEAPONS"
WEAPON = "AK-47"
SKIN = "AK-47_CASE_HARDENED"

VIEWS = ["Front", "Back", "Top", "Left", "Right"]
PATTERNS = range(1001)

OUTPUT_FOLDER = "AK-47_Case_Hardened"


def download_image(view, seed):
    # Create a separate folder for each angle
    folder = os.path.join(OUTPUT_FOLDER, view)
    os.makedirs(folder, exist_ok=True)

    # Filename corresponds exactly to the pattern seed
    filepath = os.path.join(folder, f"seed_{seed}.webp")

    if os.path.exists(filepath):
        return "skipped"

    url = (
        f"{BASE_URL}/{CATEGORY}/{WEAPON}/"
        f"{SKIN}/{view}/{seed}.webp"
    )

    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        if "image/" not in response.headers.get("Content-Type", ""):
            return f"invalid image: {url}"

        with open(filepath, "wb") as file:
            file.write(response.content)

        return "downloaded"

    except requests.RequestException as error:
        return f"error: {error}"


def main():
    tasks = [
        (view, seed)
        for view in VIEWS
        for seed in PATTERNS
    ]

    downloaded = 0
    skipped = 0
    errors = []

    print(f"Starting download: {len(tasks)} images")

    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = {
            executor.submit(download_image, view, seed): (view, seed)
            for view, seed in tasks
        }

        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()

            if result == "downloaded":
                downloaded += 1
            elif result == "skipped":
                skipped += 1
            else:
                errors.append((futures[future], result))

            if i % 100 == 0:
                print(f"Progress: {i}/{len(tasks)}")

    print("\nDownload finished!")
    print(f"Downloaded: {downloaded}")
    print(f"Skipped: {skipped}")
    print(f"Errors: {len(errors)}")

    for error in errors[:10]:
        print(error)


if __name__ == "__main__":
    main()
