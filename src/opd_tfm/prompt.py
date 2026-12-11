"""The same structured context drives teacher inputs and student prompts."""

from .benchmarks import BENCHMARKS

TEMPLATE_VERSION = "regression-v3"
CHAT_OPTIONS = {"enable_thinking": False}

CONCRETE_INTRO = """Predict the concrete compressive strength at the stated testing age.
The target is measured in megapascals (MPa). Use the labeled examples
to estimate the strength of the query mix.

All ingredient amounts are in kg/m^3.
slag means blast furnace slag. ash means fly ash.
sp means superplasticizer. coarse means coarse aggregate.
fine means fine aggregate.
age is the testing age in days."""


def render_prompt(context, query, dataset):
    columns = context["columns"]

    def features(row):
        return " | ".join(f"{key}={value}" for key, value in zip(columns, row["features"], strict=True))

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
        intro, heading = benchmark.intro, benchmark.query_heading
        lower, upper = benchmark.bounds
        output = f"decimal number between {lower} and {upper} inclusive"
    first_character = "a digit or a leading minus sign" if dataset == "synthetic" else "a digit"
    examples = "\n".join(f"{features(row)} -> {row['target']}" for row in context["examples"])
    return [{"role": "user", "content": (
        f"{intro}\n\nLabeled examples\n{examples}\n\n"
        f"{heading}\n{features(query)}\n\n"
        f"Start your response immediately with {first_character}. "
        f"Return exactly one {output} with two digits after the decimal point. "
        "End your response after the second decimal digit. "
        "Do not include an explanation, reasoning, labels, units, or any other text."
    )}]


def prompt_ids(tokenizer, messages):
    return tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=False, **CHAT_OPTIONS,
    )
