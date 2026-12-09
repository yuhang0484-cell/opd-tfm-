"""The same structured context drives teacher inputs and student prompts."""

from .data import CONCRETE_COLUMNS

TEMPLATE_VERSION = "regression-v1"
CHAT_OPTIONS = {"enable_thinking": False}

CONCRETE_INTRO = """Predict the concrete compressive strength at the stated testing age.
The target is measured in megapascals (MPa). Use the labeled examples
to estimate the strength of the query mix.

All ingredient amounts are in kg/m^3.
slag means blast furnace slag. ash means fly ash.
sp means superplasticizer. coarse means coarse aggregate.
fine means fine aggregate.
age is the testing age in days."""


def render_prompt(context, query):
    columns = context["columns"]

    def features(row):
        return " | ".join(f"{key}={value}" for key, value in zip(columns, row["features"], strict=True))

    concrete = tuple(columns) == CONCRETE_COLUMNS
    intro = CONCRETE_INTRO if concrete else "Predict the target for the query using the labeled examples."
    output = "nonnegative decimal number" if concrete else "decimal number, which may be negative,"
    examples = "\n".join(f"{features(row)} -> {row['target']}" for row in context["examples"])
    return [{"role": "user", "content": (
        f"{intro}\n\nLabeled examples\n{examples}\n\n"
        f"Query mix\n{features(query)}\n\n"
        f"Return only one {output} with exactly two digits\nafter the decimal point."
    )}]


def prompt_ids(tokenizer, messages):
    return tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=False, **CHAT_OPTIONS,
    )
