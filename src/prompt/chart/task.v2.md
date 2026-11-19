Request: {{ question }}

Dataset: {{ row_count }} rows.
{% if truncated %}
Note: the dataset was truncated by the row limit.
{% endif %}

Columns (JSON):
{{ columns_json }}
{% if sample %}

Example rows (shape only):
{{ sample_json }}
{% endif %}

Use only the column names listed above. Write `title`, `x_title` and `y_title` in the same language as the Request line (an English request gets English titles).
