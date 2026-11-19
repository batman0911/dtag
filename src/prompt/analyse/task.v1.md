Question: {{ question }}

Dataset: {{ row_count }} rows; columns: {{ columns | join(", ") }}.
{% if truncated %}
WARNING: the dataset was truncated by the row limit, so totals may be incomplete. Mention this in caveats.
{% endif %}

Statistical profile (JSON):
{{ profile_json }}
{% if sample %}

Example rows (shape only, not for computing statistics):
{{ sample_json }}
{% endif %}
