import csv

MAX_VEHICLES = 20  # assumed max per frame

input_csv = "analytics/vehicle_counts_all.csv"
output_csv = "analytics/traffic_density_all.csv"

with open(input_csv, "r") as infile, open(output_csv, "w", newline="") as outfile:
    reader = csv.DictReader(infile)
    writer = csv.writer(outfile)
    writer.writerow(["Image_Name", "Vehicle_Count", "Traffic_Density_Index"])

    for row in reader:
        count = int(row["Vehicle_Count"])
        density = round(count / MAX_VEHICLES, 2)
        writer.writerow([row["Image_Name"], count, density])

print("✅ Traffic Density Index computed for all images")
