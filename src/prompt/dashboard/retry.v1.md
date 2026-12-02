{% if previous %}Your previous layout: {{ previous }}
{% endif %}It was rejected:
{% for e in errors %}- {{ e }}
{% endfor %}Return the whole corrected layout.
