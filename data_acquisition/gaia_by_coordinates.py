import pandas as pd
import astropy.units as u
from astropy.coordinates import SkyCoord
from astroquery.gaia import Gaia
import argparse
from pathlib import Path

Gaia.ROW_LIMIT = 1
Gaia.MAIN_GAIA_TABLE = "gaiadr3.gaia_source"

parser = argparse.ArgumentParser(description="Retrieve Gaia DR3 sources using ICRS coordinates and a 3 arcsec cone search.")
parser.add_argument("--input", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--ra-column", default="Ra", help="Right ascension column in decimal degrees.")
parser.add_argument("--dec-column", default="De", help="Declination column in decimal degrees.")
args = parser.parse_args()
input_file, output_file = args.input, args.output
if input_file.resolve() == output_file.resolve() or output_file.exists():
    parser.error("Choose a new output filename distinct from the input.")
if output_file.suffix.lower() != ".xlsx":
    parser.error("Output must be an .xlsx file.")
df_targets = pd.read_excel(input_file)
output_file.parent.mkdir(parents=True, exist_ok=True)

first_write = True

for index, row in df_targets.iterrows():
    ra_val = row[args.ra_column]
    dec_val = row[args.dec_column]

    print(f"Querying: RA={ra_val}, Dec={dec_val}")

    coord = SkyCoord(ra=ra_val, dec=dec_val, unit=(u.deg, u.deg), frame="icrs")

    try:
        job = Gaia.cone_search_async(coord, radius=3.0 * u.arcsec, table_name="gaiadr3.gaia_source")
        result = job.get_results()
    except Exception as e:
        print(f"Gaia error: {e}")
        continue

    if len(result) == 0:
        print("No match found.")
        continue

    df = result.to_pandas()
    # Excel stores at most 15 significant digits in numeric cells.
    # Derive the source ID from the exact DR3 designation, not a float.
    if "designation" not in df.columns:
        raise ValueError("Missing Gaia DR3 designation; cannot verify source_id.")
    ids = df["designation"].astype("string").str.extract(r"^Gaia DR3 (\d+)$", expand=False)
    if ids.isna().any():
        raise ValueError("Unexpected Gaia designation; expected Gaia DR3.")
    df["source_id"] = ids
    for col in ("solution_id", "random_index"):
        if col in result.colnames:
            df[col] = [str(int(v)) if not pd.isna(v) and not getattr(v, "mask", False) else None for v in result[col]]
    df["input_ra"] = ra_val
    df["input_dec"] = dec_val

    found_coord = SkyCoord(
        ra=df.loc[0, "ra"] * u.deg,
        dec=df.loc[0, "dec"] * u.deg,
        frame="icrs"
    )
    df["separation_arcsec"] = coord.separation(found_coord).arcsecond

    if first_write:
        df.to_excel(output_file, index=False)
        first_write = False
    else:
        with pd.ExcelWriter(output_file, mode="a", if_sheet_exists="overlay", engine="openpyxl") as writer:
            startrow = writer.sheets["Sheet1"].max_row
            df.to_excel(writer, index=False, header=False, startrow=startrow)

print("\nCompleted.")
