f = open(r'd:\Traffic Ai\traffic_web_app.py', encoding='utf-8')
lines = f.readlines()
f.close()
print("Total lines:", len(lines))
closes = [str(i+1) for i, l in enumerate(lines) if l.strip() == '"""']
print("Triple-quote close lines:", closes[:15])
