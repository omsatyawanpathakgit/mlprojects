
import pandas as pd
import numpy as np
import re
import html


text_columns = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]


categorical_columns = [
    "location",
    "department",
    "salary_range",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function"
]


numeric_columns = [
    "telecommuting",
    "has_company_logo",
    "has_questions"
]


def prepare_raw_data(data):

    data = data.copy()

    # Handle empty strings in original columns
    for col in data.select_dtypes(include="object").columns:

        data[col] = data[col].replace(
            r"^\s*$",
            np.nan,
            regex=True
        )

    # Clean and combine textual features
    def clean_text(value):

        if pd.isna(value):
            return ""

        value = html.unescape(str(value))
        value = re.sub(r"\s+", " ", value)

        return value.strip()

    data["job_text"] = data[text_columns].apply(

        lambda row: " ".join(
            clean_text(value) for value in row
        ),

        axis=1
    )

    # Return combined text and original non-text features
    return data[
        ["job_text"] +
        categorical_columns +
        numeric_columns
    ]
