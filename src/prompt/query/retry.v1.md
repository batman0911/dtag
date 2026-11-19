{% if previous %}Your previous plan: {{ previous }}
{% endif %}It was rejected:
{% for e in errors %}- {{ e }}
{% endfor %}Return a corrected plan.
