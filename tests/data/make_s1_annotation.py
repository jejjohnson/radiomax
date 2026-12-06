"""Write the Sentinel-1 GRD annotation fixture that the SAR geometry tests read.

radiomax reads no files, so the fixture holds only what the range-Doppler tests
need, as numbers: the orbit's state vectors, the image timing, the
slant-to-ground polynomials and the geolocation grid of one product annotation.
Times are seconds after the first line. The annotation XML is the product's
``annotation/iw-vv.xml``, read anonymously from Microsoft Planetary Computer
(collection ``sentinel-1-grd``, item
``S1A_IW_GRDH_1SDV_20230601T053543_20230601T053608_048788_05DE01``). Run it from
radiomax's root:

    uv run python tests/data/make_s1_annotation.py <iw-vv.xml> <item id> <out.json>
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import cyclopts
from loguru import logger


app = cyclopts.App()


def _seconds(text: str, epoch: datetime) -> float:
    """Seconds after ``epoch`` of an annotation's UTC time."""
    return (datetime.fromisoformat(text) - epoch).total_seconds()


def _floats(node: ET.Element, tag: str) -> list[float]:
    """The numbers of a space-separated list element."""
    return [float(word) for word in node.findtext(tag, "").split()]


@app.default
def main(annotation: Path, item: str, out: Path) -> None:
    """Extract the fixture from a product annotation.

    Args:
        annotation: The product annotation XML (``annotation/iw-vv.xml``).
        item: The STAC item id it came from, stored with the numbers.
        out: The JSON file to write.
    """
    root = ET.parse(annotation).getroot()
    image = root.find("imageAnnotation/imageInformation")
    if image is None:
        msg = f"{annotation} has no imageInformation"
        raise ValueError(msg)
    first_line = image.findtext("productFirstLineUtcTime", "")
    epoch = datetime.fromisoformat(first_line)
    orbits = root.findall("generalAnnotation/orbitList/orbit")
    conversions = root.findall(
        "coordinateConversion/coordinateConversionList/coordinateConversion"
    )
    grid = root.findall("geolocationGrid/geolocationGridPointList/geolocationGridPoint")
    range_sampling_rate = float(
        root.findtext("generalAnnotation/productInformation/rangeSamplingRate", "")
    )
    fixture = {
        "source": {
            "item": item,
            "file": "annotation/iw-vv.xml",
            "collection": "sentinel-1-grd (Microsoft Planetary Computer)",
            "epoch": first_line,
            "pass": root.findtext("generalAnnotation/productInformation/pass"),
        },
        "orbit_time": [_seconds(o.findtext("time", ""), epoch) for o in orbits],
        "orbit_position": [
            [float(o.findtext(f"position/{axis}", "")) for axis in "xyz"]
            for o in orbits
        ],
        "orbit_velocity": [
            [float(o.findtext(f"velocity/{axis}", "")) for axis in "xyz"]
            for o in orbits
        ],
        "first_line_time": 0.0,
        "azimuth_interval": float(image.findtext("azimuthTimeInterval", "")),
        "slant_range_time": float(image.findtext("slantRangeTime", "")),
        "range_sampling_interval": 1.0 / range_sampling_rate,
        "ground_spacing": float(image.findtext("rangePixelSpacing", "")),
        "number_of_lines": int(image.findtext("numberOfLines", "")),
        "number_of_samples": int(image.findtext("numberOfSamples", "")),
        "srgr_time": [
            _seconds(c.findtext("azimuthTime", ""), epoch) for c in conversions
        ],
        "srgr_origin": [float(c.findtext("sr0", "")) for c in conversions],
        "srgr_coefficients": [_floats(c, "srgrCoefficients") for c in conversions],
        "grid_time": [_seconds(g.findtext("azimuthTime", ""), epoch) for g in grid],
        "grid_slant_range_time": [
            float(g.findtext("slantRangeTime", "")) for g in grid
        ],
        "grid_line": [float(g.findtext("line", "")) for g in grid],
        "grid_pixel": [float(g.findtext("pixel", "")) for g in grid],
        "grid_latitude": [float(g.findtext("latitude", "")) for g in grid],
        "grid_longitude": [float(g.findtext("longitude", "")) for g in grid],
        "grid_height": [float(g.findtext("height", "")) for g in grid],
    }
    out.write_text(json.dumps(fixture, indent=1) + "\n")
    logger.info(
        "{}: {} state vectors, {} srgr sets, {} grid points",
        out,
        len(orbits),
        len(conversions),
        len(grid),
    )


if __name__ == "__main__":
    app()
