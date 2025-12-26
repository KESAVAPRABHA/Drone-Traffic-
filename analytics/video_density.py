import csv

MAX_VEHICLES = 20  # adjust if needed

input_csv = "analytics/visdrone_video_counts.csv"
output_csv = "analytics/visdrone_video_density.csv"

with open(input_csv, "r") as infile, open(output_csv, "w", newline="") as outfile:
    reader = csv.DictReader(infile)
    writer = csv.writer(outfile)

    writer.writerow(["Frame", "Vehicle_Count", "Traffic_Density"])

    for row in reader:
        count = int(row["Vehicle_Count"])
        density = round(count / MAX_VEHICLES, 3)
        writer.writerow([row["Frame"], count, density])

print("✅ Traffic density calculated for video")
