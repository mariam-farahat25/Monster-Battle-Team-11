Monster Battle | Computational Perception | Student 9 + integration fixes

1. فك الضغط وافتح مجلد monster في VS Code. يجب وجود Python 3.10 أو أحدث.
2. افتح Terminal داخل المجلد ونفّذ:
   python -m pip install -r requirements.txt
3. الاختبارات البرمجية المستقلة:
   python test_monster.py .
4. اختبار الجزء التاسع (بيانات اصطناعية، وليس دقة YOLO الحقيقية):
   python -m modules.p09_test_runner
5. تشغيل اللعبة:
   python main.py
   1 Attack / 2 Guard / 3 Heal / R Reset / Q Exit
   يجب وضع جسم مدعوم على كل جانب من الكاميرا.
   python main.py --mock   (عرض محاكاة بدون كاميرا، ولا يحفظ نتائج في Pokédex)
6. اختبار دقة الاكتشاف بالكاميرا بعد الحصول على موافقة المشاركين:
   python live_accuracy_test.py --consent
   استخدم 15 جسمًا حقيقيًا مختلفًا حسب الفئة التي تظهر على الشاشة؛ 20 وضعية لكل جسم.
   ضع جسمًا واحدًا فقط في الجانب المطلوب، غيّر زاويته أو مسافته أو موقعه في كل وضعية، ثم اضغط Space مرة واحدة.
   Q للخروج؛ النتائج الجزئية تُحفظ أيضًا ولا تعتبر اختبارًا كاملًا.
   CSV و TXT في مجلد reports. لا يتم حفظ الصور أو الفيديو.
   إذا تعذر فتح الكاميرا جرب: python live_accuracy_test.py --consent --camera 1

التسليم لليدر: الملف المضغوط كاملًا، ومعه docs/FINAL_REPORT.txt، ونتائج الكاميرا بعد تنفيذها.
النموذج YOLOv5s موجود ومدرب مسبقًا. لا يلزم تدريبه من جديد وفق خطة المشروع.
نتائج المحاكاة ليست دقة كاميرا حقيقية. لا يوجد تحقق بالكاميرا من جهة بيئة الاختبار الحالية.
