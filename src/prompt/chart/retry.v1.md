{% if previous %}Your previous spec: {{ previous }}
{% endif %}It was rejected:
{% for e in errors %}- {{ e }}
{% endfor %}Return a corrected spec.
