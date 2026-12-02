Request: {{ question }}

Table: {{ row_count }} rows.
{% if truncated %}
WARNING: the table was truncated by the row limit; mention it in the summary.
{% endif %}

Columns (JSON, with their type and statistics):
{{ columns_json }}

Charts (JSON, numbered):
{{ charts_json }}

Analysis (JSON):
{{ analysis_json }}

Write the title, summary and KPI labels in the same language as the Request line.
