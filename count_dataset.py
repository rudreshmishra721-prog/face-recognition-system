import os, collections

files = [f for f in os.listdir("dataset") if f.lower().endswith((".jpg", ".png"))]
counts = collections.Counter()
for f in files:
    parts = f.split(".")
    if len(parts) >= 3:
        counts[parts[1]] += 1

print("Files per ID:", dict(counts))
print("Total images:", len(files))
