import requests

policy = """We collect your email address and browsing history when you use our services.
We may share your personal information with third party advertisers and marketing
partners for their own purposes. We use industry standard encryption to protect your
data in transit. We may modify this privacy policy at any time without prior notice
to you. We retain your personal data indefinitely unless you request deletion.
You can access, edit, or delete your account information at any time from your
settings page."""

r = requests.post("http://localhost:5000/analyze", json={"text": policy})
print("Status:", r.status_code)
import json
print(json.dumps(r.json(), indent=2))
