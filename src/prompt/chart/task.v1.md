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
