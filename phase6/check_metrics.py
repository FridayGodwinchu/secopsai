import psycopg2
import json

conn = psycopg2.connect('postgresql://secopsai_app:app_pass_change_in_prod@localhost:5432/secopsai')
cur = conn.cursor()
cur.execute("SELECT detail FROM audit_log WHERE action='alert_fired'")
rows = cur.fetchall()

malicious = 0
benign = 0
containment = 0

for row in rows:
    d = row[0] if isinstance(row[0], dict) else json.loads(row[0])
    if d.get('verdict') == 'malicious':
        malicious += 1
    else:
        benign += 1
    containment += len(d.get('containment', []))

print(f'Malicious alerts : {malicious}')
print(f'Benign alerts    : {benign}')
print(f'Containment actions: {containment}')
cur.close()
conn.close()