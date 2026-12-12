"""Source readers and task definitions for the public regression benchmarks."""

import csv
from dataclasses import dataclass
from io import TextIOWrapper
from typing import Callable
from zipfile import ZipFile

BOSTON_COLUMNS = ("crim", "zn", "indus", "chas", "nox", "rm", "age", "dis", "rad", "tax", "ptratio", "lstat")
MOVIE_GENRES = ("Action", "Animation", "Comedy", "Drama", "Documentary", "Romance")
MOVIE_INPUTS = ("year", "rating", "votes", *MOVIE_GENRES)
REVIEW_COLUMNS = ("effectiveness", "side_effect_severity", "benefits_words", "side_effects_words")
EFFECTIVENESS = {label: rank for rank, label in enumerate(
    ("Ineffective", "Marginally Effective", "Moderately Effective", "Considerably Effective", "Highly Effective"), 1
)}
SIDE_EFFECTS = {label: rank for rank, label in enumerate(
    ("No Side Effects", "Mild Side Effects", "Moderate Side Effects", "Severe Side Effects", "Extremely Severe Side Effects"), 1
)}
REVIEW_INPUTS = {"rating", "effectiveness", "sideEffects", "benefitsReview", "sideEffectsReview"}
AIRFOIL_COLUMNS = ("frequency_hz", "attack_deg", "chord_m", "velocity_mps", "displacement_m")
WINE_COLUMNS = (
    "fixed_acidity", "volatile_acidity", "citric_acid", "residual_sugar", "chlorides",
    "free_sulfur_dioxide", "total_sulfur_dioxide", "density", "ph", "sulphates", "alcohol",
)


@dataclass(frozen=True)
class Benchmark:
    columns: tuple[str, ...]
    intro: str
    query_heading: str
    unit: str
    bounds: tuple[str, str]
    read: Callable


def read_boston(source):
    """Read the two-line records from the original StatLib release."""
    lines = source.read_text(encoding="ascii").splitlines()
    offset = next((idx for idx, line in enumerate(lines) if line.strip().startswith("MEDV ")), None)
    if offset is None:
        raise ValueError("Expected the StatLib Boston Housing text file with a MEDV header")
    raw = [line.split() for line in lines[offset + 1:] if line.strip()]
    if len(raw) != 1012:
        raise ValueError("Expected exactly 506 two-line StatLib Boston records")
    rows = []
    for idx, (first, second) in enumerate(zip(raw[::2], raw[1::2], strict=True), 1):
        if len(first) != 11 or len(second) != 3:
            raise ValueError(f"Invalid Boston Housing record {idx}")
        # The first value on the second line is the B variable.
        rows.append((f"{idx:04d}", (*first, *second[1:])))
    return rows, None


def read_movies(source):
    """Read the maintained ggplot2movies source CSV and keep one listing per title/year."""
    rows, seen = [], set()
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"title", "length", *MOVIE_INPUTS} <= set(reader.fieldnames or []):
            raise ValueError("Expected the ggplot2movies source CSV with year, length, ratings and genre flags")
        for idx, row in enumerate(reader, 1):
            values = tuple(row[key] for key in (*MOVIE_INPUTS, "length"))
            if any(value is None or not value.strip() for value in values) or not row["title"]:
                raise ValueError(f"Missing required movie metadata in record {idx}")
            if any(row[key] not in {"0", "1"} for key in MOVIE_GENRES):
                raise ValueError(f"Invalid movie genre indicator in record {idx}")
            title = (row["title"].strip().casefold(), row["year"])
            if title not in seen:
                seen.add(title)
                rows.append((f"{idx:05d}", values))
    return rows, None


def read_druglib(source):
    """Read the two original UCI splits and derive only numeric inputs."""
    parts = []
    with ZipFile(source) as archive:
        for split in ("Train", "Test"):
            name = f"drugLib{split}_raw.tsv"
            if name not in archive.namelist():
                raise ValueError(f"Expected {name} in the original UCI DrugLib ZIP")
            rows = []
            with TextIOWrapper(archive.open(name), encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream, delimiter="\t")
                if not REVIEW_INPUTS <= set(reader.fieldnames or []):
                    raise ValueError(f"Unexpected UCI DrugLib columns in {name}")
                for idx, row in enumerate(reader, 1):
                    if any(row[key] is None for key in REVIEW_INPUTS):
                        raise ValueError(f"Incomplete DrugLib record in {name} at row {idx}")
                    effect = EFFECTIVENESS.get(row["effectiveness"])
                    severity = SIDE_EFFECTS.get(row["sideEffects"])
                    if effect is None or severity is None:
                        raise ValueError(f"Unknown DrugLib ordinal category in {name} at row {idx}")
                    rows.append((f"{split.lower()}:{idx:04d}", (
                        effect, severity, len(row["benefitsReview"].split()),
                        len(row["sideEffectsReview"].split()), row["rating"],
                    )))
            parts.append(rows)
    return tuple(parts)


def read_airfoil(source):
    """Read the headerless UCI Airfoil Self-Noise data in its published column order."""
    records = [line.split() for line in source.read_text(encoding="ascii").splitlines() if line.strip()]
    if len(records) != 1503:
        raise ValueError("Expected 1,503 records in the original UCI airfoil_self_noise.dat")
    return [(f"{index:04d}", values) for index, values in enumerate(records, 1)], None


def read_red_wine(source):
    """Read the original semicolon-delimited UCI red wine release."""
    with source.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.reader(stream, delimiter=";"))
    expected = (*WINE_COLUMNS, "quality")
    if len(records) != 1600 or tuple(name.lower().replace(" ", "_") for name in records[0]) != expected:
        raise ValueError("Expected the UCI winequality-red.csv header and 1,599 data rows")
    return [(f"{index:04d}", values) for index, values in enumerate(records[1:], 1)], None


BENCHMARKS = {
    "boston-housing": Benchmark(
        BOSTON_COLUMNS,
        """Predict the historical census tract's median value of owner-occupied homes in thousands of US dollars.
Use the labeled examples to estimate the median value for the query tract.

crim is the per capita crime rate. zn is the share of land zoned for large residential lots.
indus is the non-retail business land share. chas indicates a tract bordering the Charles River.
nox is nitric oxides concentration. rm is mean rooms per dwelling. age is the share of older dwellings.
dis is weighted distance to jobs. rad is highway access. tax is the property tax rate.
ptratio is the pupil-teacher ratio. lstat is the historical lower-status population percentage.""",
        "Query census tract", "thousand USD", ("0", "50"), read_boston,
    ),
    "movie-runtime": Benchmark(
        ("year", "rating", "votes", *(genre.lower() for genre in MOVIE_GENRES)),
        """Predict the runtime of a movie in minutes.
Use the labeled examples to estimate the query movie's runtime.

year is the release year. rating is the mean audience score. votes counts submitted ratings.
The remaining columns use 1 for an assigned genre and 0 otherwise.""",
        "Query movie", "minutes", ("1", "6000"), read_movies,
    ),
    "druglib-satisfaction": Benchmark(
        REVIEW_COLUMNS,
        """Predict the reviewer's overall satisfaction score on the 1 to 10 scale.
Use the labeled examples to estimate the score for the query review.

effectiveness runs from 1 (ineffective) to 5 (highly effective).
side_effect_severity runs from 1 (none) to 5 (extremely severe).
benefits_words and side_effects_words count the words in their respective review fields.""",
        "Query review", "points (1–10)", ("1", "10"), read_druglib,
    ),
    "airfoil-noise": Benchmark(
        AIRFOIL_COLUMNS,
        """Predict the scaled sound pressure level of an airfoil in decibels.
Use the labeled examples to estimate the sound pressure level for the query conditions.

frequency_hz is the frequency. attack_deg is the angle of attack in degrees.
chord_m is the chord length in meters. velocity_mps is the free-stream velocity in meters per second.
displacement_m is the suction-side displacement thickness in meters.""",
        "Query airfoil conditions", "dB", ("0", "200"), read_airfoil,
    ),
    "red-wine-quality": Benchmark(
        WINE_COLUMNS,
        """Predict the sensory quality score of a red Vinho Verde wine on the 0 to 10 scale.
Use the labeled examples to estimate the query wine's quality.

fixed_acidity, volatile_acidity, and citric_acid describe acidity. residual_sugar is the remaining sugar.
chlorides describe the salt content. free_sulfur_dioxide and total_sulfur_dioxide measure sulfur dioxide.
density measures mass per volume. ph is acidity on the pH scale. sulphates measure sulfate content.
alcohol is alcohol by volume.""",
        "Query wine", "points (0–10)", ("0", "10"), read_red_wine,
    ),
}



def target_unit(dataset):
    if dataset in BENCHMARKS:
        return BENCHMARKS[dataset].unit
    return {"uci-concrete-165": "MPa", "synthetic": "target units"}[dataset]
