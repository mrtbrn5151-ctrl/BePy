import pandas as pd
import astropy.units as u
from astropy.coordinates import SkyCoord
from astroquery.gaia import Gaia
from astroquery.simbad import Simbad
import argparse
from pathlib import Path
import time

Gaia.ROW_LIMIT = 1
Gaia.MAIN_GAIA_TABLE = "gaiadr3.gaia_source"
Simbad.TIMEOUT = 60

parser = argparse.ArgumentParser(description="Retrieve Gaia DR3 data using SIMBAD names and a 3 arcsec cone search.")
parser.add_argument("--input", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
input_file = args.input
output_file = args.output
if input_file.resolve() == output_file.resolve():
    parser.error("Input and output must be different files.")
if output_file.exists():
    parser.error(f"Output already exists: {output_file}. Choose a new filename.")
if output_file.suffix.lower() != ".xlsx":
    parser.error("Output must be an .xlsx file.")
df_targets = pd.read_excel(input_file)
output_file.parent.mkdir(parents=True, exist_ok=True)

first_write = True

for index, row in df_targets.iterrows():
    # Select the first available identifier: catID, Name, then HD.
    if "catID" in df_targets.columns and pd.notna(row["catID"]) and str(row["catID"]).strip():
        name_val = str(row["catID"]).strip()
    elif "Name" in df_targets.columns and pd.notna(row["Name"]) and str(row["Name"]).strip():
        name_val = str(row["Name"]).strip()
    elif "HD" in df_targets.columns and pd.notna(row["HD"]):
        try:
            name_val = f"HD {int(row['HD'])}"
        except Exception:
            name_val = f"HD {row['HD']}"
    else:
        print("No identifier found.")
        continue

    print(f"Querying: Name={name_val}")

    # Resolve sky coordinates through SIMBAD.
    try:
        simbad_result = Simbad.query_object(name_val)

        if simbad_result is None or len(simbad_result) == 0:
            print("Identifier could not be resolved.")
            continue

        # Handle column names returned by different astroquery versions.
        ra_col = "ra" if "ra" in simbad_result.colnames else "RA"
        dec_col = "dec" if "dec" in simbad_result.colnames else "DEC"

        ra_res = simbad_result[ra_col][0]
        dec_res = simbad_result[dec_col][0]

        # Accept decimal degrees or sexagesimal coordinates.
        try:
            coord = SkyCoord(
                ra=float(ra_res) * u.deg,
                dec=float(dec_res) * u.deg,
                frame="icrs"
            )
        except Exception:
            coord = SkyCoord(
                ra_res,
                dec_res,
                unit=(u.hourangle, u.deg),
                frame="icrs"
            )

    except Exception as e:
        print(f"SIMBAD error: {e}")
        continue

    # --- Gaia cone search ---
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
    df["input_name"] = name_val
    df["input_ra"] = coord.ra.deg
    df["input_dec"] = coord.dec.deg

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

    # Allow a short delay between SIMBAD requests.
    time.sleep(0.2)

print(f"\nCompleted. Output: {output_file}" if not first_write else "No matches saved; no output workbook created.")
