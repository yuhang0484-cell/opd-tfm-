"""The same structured context drives teacher inputs and student prompts."""

from .benchmarks import BENCHMARKS, target_unit

TEMPLATE_VERSION = "regression-v2"
MIXED_TEMPLATE_VERSION = "regression-mixed-v1"
CHAT_OPTIONS = {"enable_thinking": False}

CONCRETE_INTRO = """Predict the concrete compressive strength at the stated testing age.
The target is measured in megapascals (MPa). Use the labeled examples
to estimate the strength of the query mix.

All ingredient amounts are in kg/m^3.
slag means blast furnace slag. ash means fly ash.
sp means superplasticizer. coarse means coarse aggregate.
fine means fine aggregate.
age is the testing age in days."""


def feature_text(columns, row):
    return " | ".join(f"{key}={value}" for key, value in zip(columns, row["features"], strict=True))


def labeled_examples(table):
    return "\n".join(f"{feature_text(table['columns'], row)} -> {row['target']}" for row in table["examples"])


def training_template(dataset):
    return MIXED_TEMPLATE_VERSION if dataset == "mixed" else TEMPLATE_VERSION


def render_prompt(context, query, dataset):
    tables = context.get("tables")
    table = context if tables is None else tables[dataset]
    columns = table["columns"]
    if dataset == "uci-concrete-165":
        intro, heading = CONCRETE_INTRO, "Query mix"
        output = "nonnegative decimal number"
    elif dataset == "synthetic":
        intro, heading = "Predict the target for the query using the labeled examples.", "Query mix"
        output = "decimal number"
    else:
        benchmark = BENCHMARKS[dataset]
        if tuple(columns) != benchmark.columns:
            raise ValueError(f"Unexpected prompt feature order for {dataset}")
        intro, heading = benchmark.intro, "Query record"
        lower, upper = benchmark.bounds
        output = f"decimal number between {lower} and {upper} inclusive"
    first_character = "a digit or a leading minus sign" if dataset == "synthetic" else "a digit"
    if tables is None:
        examples = labeled_examples(table)
    else:
        intro = (f"{intro}\n\nThe examples below are grouped by dataset. "
                 f"Use the labeled examples from [{dataset}] to answer the query. "
                 "Each dataset has its own features and target units.")
        examples = "\n\n".join(f"[{name}] (target unit: {target_unit(name)})\n{labeled_examples(tables[name])}"
                               for name in sorted(tables))
        heading = f"{heading} [{dataset}]"
    return [{"role": "user", "content": (
        f"{intro}\n\nLabeled examples\n{examples}\n\n"
        f"{heading}\n{feature_text(columns, query)}\n\n"
        f"Start your response immediately with {first_character}. "
        f"Return exactly one {output} with two digits after the decimal point. "
        "End your response after the second decimal digit. "
        "Do not include an explanation, reasoning, labels, units, or any other text."
    )}]


def prompt_ids(tokenizer, messages):
    return tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=False, **CHAT_OPTIONS,
    )
