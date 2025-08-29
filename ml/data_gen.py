"""合成训练数据。
输出: ml/train_data.csv
字段: student_id,lecturer_id,day,slot_index,label,student_free_rate,lecturer_free_rate
"""
import csv, random, os

OUT = 'ml/train_data.csv'
DAYS = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
# 08:00-18:00 30min 槽 -> 起点 08:00..17:30 共 20 slots
SLOTS = list(range(0, 20))

random.seed(42)

os.makedirs('ml', exist_ok=True)
with open(OUT, 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['student_id','lecturer_id','day','slot_index','label','student_free_rate','lecturer_free_rate'])
    for sid in range(1, 51):
        for lid in range(1, 21):
            for day in DAYS:
                for s in SLOTS:
                    # busy 生成
                    s_busy = random.random() < (0.25 + 0.05 * (sid % 5))
                    l_busy = random.random() < (0.20 + 0.04 * (lid % 4))
                    if not s_busy and not l_busy:
                        label = 1 if random.random() < 0.85 else 0
                    elif not s_busy and l_busy:
                        label = 1 if random.random() < 0.15 else 0
                    elif s_busy and not l_busy:
                        label = 1 if random.random() < 0.15 else 0
                    else:
                        label = 0
                    student_free_rate = round(1.0 - (0.25 + 0.05 * (sid % 5)) + random.uniform(-0.05,0.05), 3)
                    lecturer_free_rate = round(1.0 - (0.20 + 0.04 * (lid % 4)) + random.uniform(-0.05,0.05), 3)
                    w.writerow([sid,lid,day,s,label,student_free_rate,lecturer_free_rate])

print("Synthetic train data written to", OUT)