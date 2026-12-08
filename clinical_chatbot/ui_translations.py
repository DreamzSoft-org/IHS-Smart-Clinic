"""Built-in translations of the chatbot's fixed UI texts and intake questions.

Keyed by the exact English text. Urdu and Roman Urdu are the languages most
patients choose, so they are shipped here and never depend on an LLM call
(which can fail on free-tier rate limits or truncate long Urdu output).
Other Pakistani languages are translated by the LLM at runtime and cached.
"""

STATIC_UI_TRANSLATIONS: dict[str, dict[str, str]] = {
    "urdu": {
        # --- intake popup / chat chrome ---
        "Quick profile check": "مختصر پروفائل جانچ",
        "Just a few questions before we start; this helps the assistant give safer advice.":
            "شروع کرنے سے پہلے چند سوالات؛ اس سے اسسٹنٹ آپ کو زیادہ محفوظ مشورہ دے سکتا ہے۔",
        "Today's visit": "آج کی ملاقات",
        "A couple of quick questions about what brings you in today.":
            "آج آپ کس وجہ سے آئے ہیں، اس بارے میں چند مختصر سوالات۔",
        "Next": "آگے",
        "Saving…": "محفوظ ہو رہا ہے…",
        "Type a message, ask a question, or describe how you feel…":
            "پیغام لکھیں، سوال پوچھیں، یا بتائیں کہ آپ کیسا محسوس کر رہے ہیں…",
        "Please respond using the buttons above.": "براہِ کرم اوپر دیے گئے بٹنوں سے جواب دیں۔",
        "What are your symptoms?": "آپ کی علامات کیا ہیں؟",
        "Also noted; you mentioned you need {what}. I'll include that when we schedule your appointment.":
            "یہ بھی نوٹ کر لیا؛ آپ نے بتایا کہ آپ کو {what} کی ضرورت ہے۔ اپوائنٹمنٹ بُک کرتے وقت اسے شامل کیا جائے گا۔",
        "a prescription renewal and a medical note": "نسخے کی تجدید اور میڈیکل سرٹیفکیٹ",
        "a medical note": "میڈیکل سرٹیفکیٹ",
        "a prescription renewal": "نسخے کی تجدید",
        "Got it; you need {what}. Please use Web Clinic Booking on your dashboard to see a doctor.":
            "ٹھیک ہے؛ آپ کو {what} کی ضرورت ہے۔ ڈاکٹر سے ملنے کے لیے براہِ کرم اپنے ڈیش بورڈ پر Web Clinic Booking استعمال کریں۔",
        "Thanks! How can I help you today? You can ask me anything, describe your symptoms, or upload a lab report.":
            "شکریہ! آج میں آپ کی کیا مدد کر سکتا ہوں؟ آپ مجھ سے کچھ بھی پوچھ سکتے ہیں، اپنی علامات بتا سکتے ہیں، یا لیب رپورٹ اپ لوڈ کر سکتے ہیں۔",
        "I couldn't reach the server. Please try again.": "سرور سے رابطہ نہیں ہو سکا۔ براہِ کرم دوبارہ کوشش کریں۔",
        "I couldn't save that just now; please try Next again.":
            "یہ ابھی محفوظ نہیں ہو سکا؛ براہِ کرم دوبارہ \"آگے\" دبائیں۔",
        "That's taking much longer than expected; the assistant may be under heavy load. Please try again in a moment.":
            "جواب میں توقع سے زیادہ وقت لگ رہا ہے؛ اس وقت اسسٹنٹ پر زیادہ بوجھ ہو سکتا ہے۔ براہِ کرم تھوڑی دیر بعد دوبارہ کوشش کریں۔",
        "Something went wrong processing that. Please try again.": "کچھ غلط ہو گیا۔ براہِ کرم دوبارہ کوشش کریں۔",
        "Yes": "ہاں",
        "No": "نہیں",
        "Appointments are booked through the IHS Smart Clinic dashboard. Open Web Clinic Booking, choose your doctor, date and consultation mode, then upload your payment receipt there to confirm. I can still help with symptom checking, medication guidance and any other questions.":
            "اپوائنٹمنٹ IHS Smart Clinic ڈیش بورڈ کے ذریعے بُک ہوتی ہے۔ Web Clinic Booking کھولیں، اپنا ڈاکٹر، تاریخ اور ملاقات کا طریقہ منتخب کریں، پھر تصدیق کے لیے وہاں اپنی ادائیگی کی رسید اپ لوڈ کریں۔ میں یہاں علامات کی جانچ، دواؤں کی رہنمائی اور آپ کے دوسرے سوالات میں مدد کر سکتا ہوں۔",
        "Appointment": "اپوائنٹمنٹ",
        "Error": "خرابی",
        "Emergency": "ایمرجنسی",
        "Assessment": "جائزہ",
        # --- profile questions ---
        "How old are you?": "آپ کی عمر کیا ہے؟",
        "What is your gender?": "آپ کی جنس کیا ہے؟ (مرد / عورت / دیگر)",
        "Please list all of your current medications, or say 'none'.":
            "براہِ کرم وہ تمام دوائیں لکھیں جو آپ اس وقت لے رہے ہیں، یا \"کوئی نہیں\" لکھیں۔",
        "Do you have any medical conditions?": "کیا آپ کو کوئی بیماری یا طبی مسئلہ ہے؟",
        "Please list your medical conditions.": "براہِ کرم اپنی بیماریاں یا طبی مسائل لکھیں۔",
        "Do you have any known allergies to medications?": "کیا آپ کو کسی دوا سے الرجی ہے؟",
        "Please list your medication allergies.": "براہِ کرم ان دواؤں کے نام لکھیں جن سے آپ کو الرجی ہے۔",
        "Are you a regular patient of our medical group?": "کیا آپ ہمارے میڈیکل گروپ کے مستقل مریض ہیں؟",
        # --- visit questions ---
        "What's the primary reason for today's visit? Describe your main symptom or concern.":
            "آج آنے کی بنیادی وجہ کیا ہے؟ اپنی اہم علامت یا پریشانی بیان کریں۔",
        "When did it start, and did it come on suddenly or gradually?":
            "یہ کب شروع ہوا، اور کیا اچانک ہوا یا آہستہ آہستہ؟",
        "Started today; suddenly": "آج شروع ہوا؛ اچانک",
        "Started today; gradually": "آج شروع ہوا؛ آہستہ آہستہ",
        "Started 2-3 days ago": "2 سے 3 دن پہلے شروع ہوا",
        "Started 4-7 days ago": "4 سے 7 دن پہلے شروع ہوا",
        "Going on for more than a week": "ایک ہفتے سے زیادہ سے جاری ہے",
        "Recurring / comes and goes": "بار بار ہوتا ہے / آتا جاتا رہتا ہے",
        "How would you rate the severity right now?": "اس وقت تکلیف کتنی شدید ہے؟",
        "Mild; noticeable but not stopping me from daily activities":
            "ہلکی؛ محسوس ہوتی ہے مگر روزمرہ کے کام نہیں رکتے",
        "Moderate; affecting my daily activities": "درمیانی؛ روزمرہ کے کاموں پر اثر پڑ رہا ہے",
        "Severe; I can't do normal activities": "شدید؛ میں معمول کے کام نہیں کر پا رہا / رہی",
        "Very severe; I need help immediately": "بہت شدید؛ مجھے فوری مدد چاہیے",
        "Do you need any prescriptions renewed today?": "کیا آج آپ کو کسی نسخے کی تجدید کروانی ہے؟",
        "Do you need a medical note for work or school today?":
            "کیا آج آپ کو کام یا اسکول کے لیے میڈیکل سرٹیفکیٹ چاہیے؟",
    },
    "roman urdu": {
        "Quick profile check": "Mukhtasar profile check",
        "Just a few questions before we start; this helps the assistant give safer advice.":
            "Shuru karne se pehle chand sawalat; is se assistant aap ko zyada mehfooz mashwara de sakta hai.",
        "Today's visit": "Aaj ki mulaqat",
        "A couple of quick questions about what brings you in today.":
            "Aaj aap kis wajah se aaye hain, is bare mein chand mukhtasar sawalat.",
        "Next": "Aage",
        "Saving…": "Save ho raha hai…",
        "Type a message, ask a question, or describe how you feel…":
            "Message likhein, sawal poochein, ya batayein aap kaisa mehsoos kar rahe hain…",
        "Please respond using the buttons above.": "Bara-e-karam upar diye gaye buttons se jawab dein.",
        "What are your symptoms?": "Aap ki alamaat kya hain?",
        "Also noted; you mentioned you need {what}. I'll include that when we schedule your appointment.":
            "Yeh bhi note kar liya; aap ne bataya ke aap ko {what} chahiye. Appointment book karte waqt ise shamil kiya jaye ga.",
        "a prescription renewal and a medical note": "nuskhe ki tajdeed aur medical certificate",
        "a medical note": "medical certificate",
        "a prescription renewal": "nuskhe ki tajdeed",
        "Got it; you need {what}. Please use Web Clinic Booking on your dashboard to see a doctor.":
            "Theek hai; aap ko {what} chahiye. Doctor se milne ke liye bara-e-karam apne dashboard par Web Clinic Booking istemal karein.",
        "Thanks! How can I help you today? You can ask me anything, describe your symptoms, or upload a lab report.":
            "Shukriya! Aaj main aap ki kya madad kar sakta hoon? Aap mujh se kuch bhi pooch sakte hain, apni alamaat bata sakte hain, ya lab report upload kar sakte hain.",
        "I couldn't reach the server. Please try again.": "Server se rabta nahi ho saka. Bara-e-karam dobara koshish karein.",
        "I couldn't save that just now; please try Next again.":
            "Yeh abhi save nahi ho saka; bara-e-karam dobara \"Aage\" dabayein.",
        "That's taking much longer than expected; the assistant may be under heavy load. Please try again in a moment.":
            "Jawab mein umeed se zyada waqt lag raha hai; is waqt assistant par zyada bojh ho sakta hai. Bara-e-karam thori der baad dobara koshish karein.",
        "Something went wrong processing that. Please try again.": "Kuch ghalat ho gaya. Bara-e-karam dobara koshish karein.",
        "Yes": "Haan",
        "No": "Nahi",
        "Appointments are booked through the IHS Smart Clinic dashboard. Open Web Clinic Booking, choose your doctor, date and consultation mode, then upload your payment receipt there to confirm. I can still help with symptom checking, medication guidance and any other questions.":
            "Appointment IHS Smart Clinic dashboard ke zariye book hoti hai. Web Clinic Booking kholein, apna doctor, tareekh aur mulaqat ka tareeqa chunein, phir tasdeeq ke liye wahan apni payment ki raseed upload karein. Main yahan alamaat ki jaanch, dawaon ki rehnumai aur aap ke doosre sawalat mein madad kar sakta hoon.",
        "Appointment": "Appointment",
        "Error": "Masla",
        "Emergency": "Emergency",
        "Assessment": "Jaiza",
        "How old are you?": "Aap ki umar kya hai?",
        "What is your gender?": "Aap ki jins kya hai? (Mard / Aurat / Deegar)",
        "Please list all of your current medications, or say 'none'.":
            "Bara-e-karam woh tamam dawaiyan likhein jo aap is waqt le rahe hain, ya \"koi nahi\" likhein.",
        "Do you have any medical conditions?": "Kya aap ko koi bimari ya tibbi masla hai?",
        "Please list your medical conditions.": "Bara-e-karam apni bimariyan ya tibbi masail likhein.",
        "Do you have any known allergies to medications?": "Kya aap ko kisi dawa se allergy hai?",
        "Please list your medication allergies.": "Bara-e-karam un dawaon ke naam likhein jin se aap ko allergy hai.",
        "Are you a regular patient of our medical group?": "Kya aap hamare medical group ke mustaqil mareez hain?",
        "What's the primary reason for today's visit? Describe your main symptom or concern.":
            "Aaj aane ki bunyadi wajah kya hai? Apni ahem alamat ya pareshani bayan karein.",
        "When did it start, and did it come on suddenly or gradually?":
            "Yeh kab shuru hua, aur kya achanak hua ya aahista aahista?",
        "Started today; suddenly": "Aaj shuru hua; achanak",
        "Started today; gradually": "Aaj shuru hua; aahista aahista",
        "Started 2-3 days ago": "2-3 din pehle shuru hua",
        "Started 4-7 days ago": "4-7 din pehle shuru hua",
        "Going on for more than a week": "Ek hafte se zyada se jari hai",
        "Recurring / comes and goes": "Baar baar hota hai / aata jata rehta hai",
        "How would you rate the severity right now?": "Is waqt takleef kitni shadeed hai?",
        "Mild; noticeable but not stopping me from daily activities":
            "Halki; mehsoos hoti hai magar rozmarra ke kaam nahi rukte",
        "Moderate; affecting my daily activities": "Darmiyani; rozmarra ke kaamon par asar par raha hai",
        "Severe; I can't do normal activities": "Shadeed; main maamool ke kaam nahi kar pa raha / rahi",
        "Very severe; I need help immediately": "Bohat shadeed; mujhe fori madad chahiye",
        "Do you need any prescriptions renewed today?": "Kya aaj aap ko kisi nuskhe ki tajdeed karwani hai?",
        "Do you need a medical note for work or school today?":
            "Kya aaj aap ko kaam ya school ke liye medical certificate chahiye?",
    },
}


# --- Other Pakistani languages ------------------------------------------------
# One translation per line, in exactly the same order as the Urdu table above
# (checked at import time). Shipped built-in for the same reason as Urdu: the
# hosted app answers one request at a time, and translating ~50 texts through
# a free-tier LLM there is slow and often fails, leaving the popup in English.
# Native speakers are welcome to refine the wording.
_ORDER = list(STATIC_UI_TRANSLATIONS["urdu"])

_LINES = {
    "punjabi": """چھیتی پروفائل جانچ
شروع کرن توں پہلاں کجھ سوال؛ ایہدے نال اسسٹنٹ تہانوں ودھیرے محفوظ صلاح دے سکدا اے۔
اج دی ملاقات
اج تسیں کس وجہ توں آئے او، ایہدے بارے کجھ چھیتی سوال۔
اگے
محفوظ ہو رہیا اے…
سنیہا لکھو، سوال پچھو، یا دسو تسیں کیویں محسوس کر رہے او…
مہربانی کر کے اتے دتے بٹناں نال جواب دیو۔
تہاڈیاں علامتاں کیہ نیں؟
ایہ وی نوٹ کر لیا؛ تسیں دسیا کہ تہانوں {what} دی لوڑ اے۔ اپوائنٹمنٹ بک کردیاں ایہنوں شامل کیتا جاوے گا۔
نسخے دی تجدید تے میڈیکل سرٹیفکیٹ
میڈیکل سرٹیفکیٹ
نسخے دی تجدید
ٹھیک اے؛ تہانوں {what} دی لوڑ اے۔ ڈاکٹر نوں ملن لئی مہربانی کر کے اپنے ڈیش بورڈ تے Web Clinic Booking ورتو۔
شکریہ! اج میں تہاڈی کیہ مدد کر سکدا آں؟ تسیں مینوں کجھ وی پچھ سکدے او، اپنیاں علامتاں دس سکدے او، یا لیب رپورٹ اپ لوڈ کر سکدے او۔
سرور نال رابطہ نئیں ہو سکیا۔ مہربانی کر کے فیر کوشش کرو۔
ایہ ہنے محفوظ نئیں ہو سکیا؛ مہربانی کر کے فیر "اگے" دباؤ۔
جواب وچ اندازے توں ودھ ویلا لگ رہیا اے؛ ایس ویلے اسسٹنٹ تے بوہتا بوجھ ہو سکدا اے۔ مہربانی کر کے تھوڑی دیر بعد فیر کوشش کرو۔
کجھ غلط ہو گیا۔ مہربانی کر کے فیر کوشش کرو۔
ہاں
نئیں
اپوائنٹمنٹ IHS Smart Clinic ڈیش بورڈ راہیں بک ہوندی اے۔ Web Clinic Booking کھولو، اپنا ڈاکٹر، تاریخ تے ملاقات دا طریقہ چنو، فیر تصدیق لئی اوتھے اپنی ادائیگی دی رسید اپ لوڈ کرو۔ میں ایتھے علامتاں دی جانچ، دوائیاں دی رہنمائی تے تہاڈے دوجے سوالاں وچ مدد کر سکدا آں۔
اپوائنٹمنٹ
خرابی
ایمرجنسی
جائزہ
تہاڈی عمر کنی اے؟
تہاڈی جنس کیہ اے؟ (بندہ / زنانی / ہور)
مہربانی کر کے اوہ ساریاں دوائیاں لکھو جیہڑیاں تسیں ایس ویلے لے رہے او، یا "کوئی نئیں" لکھو۔
کیہ تہانوں کوئی بیماری یا طبی مسئلہ اے؟
مہربانی کر کے اپنیاں بیماریاں یا طبی مسئلے لکھو۔
کیہ تہانوں کسے دوائی توں الرجی اے؟
مہربانی کر کے اوہناں دوائیاں دے ناں لکھو جیہناں توں تہانوں الرجی اے۔
کیہ تسیں ساڈے میڈیکل گروپ دے پکے مریض او؟
اج آن دی اصل وجہ کیہ اے؟ اپنی وڈی علامت یا پریشانی دسو۔
ایہ کدوں شروع ہویا، تے کیہ اچانک ہویا یا ہولی ہولی؟
اج شروع ہویا؛ اچانک
اج شروع ہویا؛ ہولی ہولی
2 توں 3 دن پہلاں شروع ہویا
4 توں 7 دن پہلاں شروع ہویا
اک ہفتے توں ودھ ویلے توں چل رہیا اے
بار بار ہوندا اے / آندا جاندا رہندا اے
ایس ویلے تکلیف کنی شدید اے؟
ہلکی؛ محسوس ہوندی اے پر روزانہ دے کم نئیں رکدے
درمیانی؛ روزانہ دے کماں تے اثر پے رہیا اے
شدید؛ میں عام کم نئیں کر سکدا / سکدی
بہت شدید؛ مینوں فوری مدد چاہیدی اے
کیہ اج تہانوں کسے نسخے دی تجدید کروانی اے؟
کیہ اج تہانوں کم یا سکول لئی میڈیکل سرٹیفکیٹ چاہیدا اے؟""",

    "saraiki": """مختصر پروفائل جانچ
شروع کرݨ کنوں پہلے کجھ سوال؛ ایں نال اسسٹنٹ تہاکوں ودھ محفوظ صلاح ݙے سڳدے۔
اڄ دی ملاقات
اڄ تساں کیں وجہ کنوں آئے ہو، ایں بارے کجھ مختصر سوال۔
اڳوں
محفوظ تھیندا پئے…
پیغام لکھو، سوال پچھو، یا ݙسو تساں کیویں محسوس کریندے پئے ہو…
مہربانی کر تے اُتے ݙتے بٹݨاں نال جواب ݙیو۔
تہاݙیاں علامتاں کیا ہن؟
ایہ وی نوٹ کر گھدے؛ تساں ݙسائے جو تہاکوں {what} دی لوڑ ہے۔ اپوائنٹمنٹ بک کریندے ویلے ایکوں شامل کیتا ویسی۔
نسخے دی تجدید تے میڈیکل سرٹیفکیٹ
میڈیکل سرٹیفکیٹ
نسخے دی تجدید
ٹھیک ہے؛ تہاکوں {what} دی لوڑ ہے۔ ڈاکٹر نال ملݨ کیتے مہربانی کر تے اپݨے ڈیش بورڈ تے Web Clinic Booking استعمال کرو۔
شکریہ! اڄ میں تہاݙی کیا مدد کر سڳداں؟ تساں میکوں کجھ وی پچھ سڳدے ہو، اپݨیاں علامتاں ݙس سڳدے ہو، یا لیب رپورٹ اپ لوڈ کر سڳدے ہو۔
سرور نال رابطہ کائنی تھی سڳیا۔ مہربانی کر تے ولدا کوشش کرو۔
ایہ ہݨ محفوظ کائنی تھی سڳیا؛ مہربانی کر تے ولدا "اڳوں" دباؤ۔
جواب اچ توقع کنوں ودھ ویلا لڳدا پئے؛ ہݨ اسسٹنٹ تے زیادہ بوجھ تھی سڳدے۔ مہربانی کر تے تھوڑی دیر بعد ولدا کوشش کرو۔
کجھ غلط تھی ڳیا۔ مہربانی کر تے ولدا کوشش کرو۔
ہا
کائنی
اپوائنٹمنٹ IHS Smart Clinic ڈیش بورڈ راہیں بک تھیندی ہے۔ Web Clinic Booking کھولو، اپݨا ڈاکٹر، تاریخ تے ملاقات دا طریقہ چݨو، ول تصدیق کیتے اُتھاں اپݨی ادائیگی دی رسید اپ لوڈ کرو۔ میں اِتھاں علامتاں دی جانچ، دوائیں دی رہنمائی تے تہاݙے ٻئے سوالاں اچ مدد کر سڳداں۔
اپوائنٹمنٹ
خرابی
ایمرجنسی
جائزہ
تہاݙی عمر کتنی ہے؟
تہاݙی جنس کیا ہے؟ (مرد / عورت / ٻیا)
مہربانی کر تے او ساریاں دوائیں لکھو جیہڑیاں تساں ہݨ گھندے پئے ہو، یا "کوئی کائنی" لکھو۔
کیا تہاکوں کوئی بیماری یا طبی مسئلہ ہے؟
مہربانی کر تے اپݨیاں بیماریاں یا طبی مسئلے لکھو۔
کیا تہاکوں کہیں دوائی کنوں الرجی ہے؟
مہربانی کر تے انہاں دوائیں دے ناں لکھو جنہاں کنوں تہاکوں الرجی ہے۔
کیا تساں ساݙے میڈیکل گروپ دے پکے مریض ہو؟
اڄ آوݨ دی اصل وجہ کیا ہے؟ اپݨی وݙی علامت یا پریشانی ݙسو۔
ایہ کݙݨ شروع تھیا، تے کیا اچانک تھیا یا ہولے ہولے؟
اڄ شروع تھیا؛ اچانک
اڄ شروع تھیا؛ ہولے ہولے
2 کنوں 3 ݙینہہ پہلے شروع تھیا
4 کنوں 7 ݙینہہ پہلے شروع تھیا
ہک ہفتے کنوں ودھ ویلے کنوں جاری ہے
وار وار تھیندا ہے / آندا ویندا راہندا ہے
ہݨ تکلیف کتنی شدید ہے؟
ہلکی؛ محسوس تھیندی ہے پر روزانہ دے کم کائنی رکدے
درمیانی؛ روزانہ دے کماں تے اثر پوندا پئے
شدید؛ میں عام کم کائنی کر سڳدا / سڳدی
بہوں شدید؛ میکوں فوری مدد چاہیدی ہے
کیا اڄ تہاکوں کہیں نسخے دی تجدید کراوݨی ہے؟
کیا اڄ تہاکوں کم یا سکول کیتے میڈیکل سرٹیفکیٹ چاہیدا ہے؟""",

    "sindhi": """مختصر پروفائل جاچ
شروع ڪرڻ کان اڳ ڪجهه سوال؛ ان سان اسسٽنٽ توهان کي وڌيڪ محفوظ صلاح ڏئي سگهي ٿو.
اڄ جي ملاقات
اڄ توهان ڪهڙي سبب سان آيا آهيو، ان بابت ڪجهه مختصر سوال.
اڳيان
محفوظ ٿي رهيو آهي…
پيغام لکو، سوال پڇو، يا ٻڌايو ته توهان ڪيئن محسوس ڪري رهيا آهيو…
مهرباني ڪري مٿي ڏنل بٽڻن سان جواب ڏيو.
توهان جون علامتون ڇا آهن؟
اهو به نوٽ ڪيو ويو؛ توهان ٻڌايو ته توهان کي {what} جي ضرورت آهي. اپائنٽمينٽ بڪ ڪرڻ وقت ان کي شامل ڪيو ويندو.
نسخي جي تجديد ۽ ميڊيڪل سرٽيفڪيٽ
ميڊيڪل سرٽيفڪيٽ
نسخي جي تجديد
ٺيڪ آهي؛ توهان کي {what} جي ضرورت آهي. ڊاڪٽر سان ملڻ لاءِ مهرباني ڪري پنهنجي ڊيش بورڊ تي Web Clinic Booking استعمال ڪريو.
مهرباني! اڄ آئون توهان جي ڪهڙي مدد ڪري سگهان ٿو؟ توهان مون کان ڪجهه به پڇي سگهو ٿا، پنهنجون علامتون ٻڌائي سگهو ٿا، يا ليب رپورٽ اپ لوڊ ڪري سگهو ٿا.
سرور سان رابطو نه ٿي سگهيو. مهرباني ڪري ٻيهر ڪوشش ڪريو.
اهو هن وقت محفوظ نه ٿي سگهيو؛ مهرباني ڪري ٻيهر "اڳيان" دٻايو.
جواب ۾ توقع کان وڌيڪ وقت لڳي رهيو آهي؛ هن وقت اسسٽنٽ تي وڌيڪ بوجهه ٿي سگهي ٿو. مهرباني ڪري ٿوري دير کان پوءِ ٻيهر ڪوشش ڪريو.
ڪجهه غلط ٿي ويو. مهرباني ڪري ٻيهر ڪوشش ڪريو.
ها
نه
اپائنٽمينٽ IHS Smart Clinic ڊيش بورڊ ذريعي بڪ ٿيندي آهي. Web Clinic Booking کوليو، پنهنجو ڊاڪٽر، تاريخ ۽ ملاقات جو طريقو چونڊيو، پوءِ تصديق لاءِ اتي پنهنجي ادائيگي جي رسيد اپ لوڊ ڪريو. آئون هتي علامتن جي جاچ، دوائن جي رهنمائي ۽ توهان جي ٻين سوالن ۾ مدد ڪري سگهان ٿو.
اپائنٽمينٽ
خرابي
ايمرجنسي
جائزو
توهان جي عمر ڪيتري آهي؟
توهان جي جنس ڇا آهي؟ (مرد / عورت / ٻيو)
مهرباني ڪري اهي سڀ دوائون لکو جيڪي توهان هن وقت وٺي رهيا آهيو، يا "ڪابه نه" لکو.
ڇا توهان کي ڪا بيماري يا طبي مسئلو آهي؟
مهرباني ڪري پنهنجون بيماريون يا طبي مسئلا لکو.
ڇا توهان کي ڪنهن دوا کان الرجي آهي؟
مهرباني ڪري انهن دوائن جا نالا لکو جن کان توهان کي الرجي آهي.
ڇا توهان اسان جي ميڊيڪل گروپ جا مستقل مريض آهيو؟
اڄ اچڻ جو بنيادي سبب ڇا آهي؟ پنهنجي مکيه علامت يا پريشاني بيان ڪريو.
اهو ڪڏهن شروع ٿيو، ۽ ڇا اوچتو ٿيو يا آهستي آهستي؟
اڄ شروع ٿيو؛ اوچتو
اڄ شروع ٿيو؛ آهستي آهستي
2 کان 3 ڏينهن اڳ شروع ٿيو
4 کان 7 ڏينهن اڳ شروع ٿيو
هڪ هفتي کان وڌيڪ عرصي کان جاري آهي
بار بار ٿيندو آهي / ايندو ويندو رهي ٿو
هن وقت تڪليف ڪيتري شديد آهي؟
هلڪي؛ محسوس ٿئي ٿي پر روزاني جا ڪم نه ٿا رڪجن
وچولي؛ روزاني جي ڪمن تي اثر پئجي رهيو آهي
شديد؛ آئون عام ڪم نه ٿو ڪري سگهان
تمام شديد؛ مون کي فوري مدد گهرجي
ڇا اڄ توهان کي ڪنهن نسخي جي تجديد ڪرائڻي آهي؟
ڇا اڄ توهان کي ڪم يا اسڪول لاءِ ميڊيڪل سرٽيفڪيٽ گهرجي؟""",

    "pashto": """لنډه د پروفایل کتنه
د پیل نه مخکې څو پوښتنې؛ دا مرستیال سره مرسته کوي چې تاسو ته خوندي مشوره درکړي.
د نن ورځې ملاقات
نن تاسو د کومې وجې له امله راغلي یاست، د دې په اړه څو لنډې پوښتنې.
بل
خوندي کېږي…
پیغام ولیکئ، پوښتنه وکړئ، یا ووایاست چې څنګه احساس کوئ…
مهرباني وکړئ د پورته تڼیو په مرسته ځواب ورکړئ.
ستاسو نښې نښانې څه دي؟
دا هم یادداشت شو؛ تاسو وویل چې تاسو ته {what} پکار دي. د ملاقات د بکولو پر مهال به دا شامل شي.
د نسخې تجدید او طبي سند
طبي سند
د نسخې تجدید
سمه ده؛ تاسو ته {what} پکار دي. د ډاکټر لیدو لپاره مهرباني وکړئ په خپل ډشبورډ کې Web Clinic Booking وکاروئ.
مننه! نن زه ستاسو څنګه مرسته کولی شم؟ تاسو کولی شئ له ما نه هر څه وپوښتئ، خپلې نښې ووایاست، یا د لابراتوار راپور پورته کړئ.
له سرور سره اړیکه ونه شوه. مهرباني وکړئ بیا هڅه وکړئ.
دا اوس خوندي نه شو؛ مهرباني وکړئ بیا "بل" کېکاږئ.
ځواب له تمې ډېر وخت نیسي؛ ښايي اوس په مرستیال ډېر فشار وي. مهرباني وکړئ لږ وروسته بیا هڅه وکړئ.
یو څه غلط شو. مهرباني وکړئ بیا هڅه وکړئ.
هو
نه
ملاقاتونه د IHS Smart Clinic ډشبورډ له لارې بکېږي. Web Clinic Booking خلاص کړئ، خپل ډاکټر، نېټه او د ملاقات ډول وټاکئ، بیا د تایید لپاره هلته د تادیې رسید پورته کړئ. زه دلته د نښو په کتنه، د درملو په لارښوونه او ستاسو په نورو پوښتنو کې مرسته کولی شم.
ملاقات
تېروتنه
بېړنی حالت
ارزونه
ستاسو عمر څومره دی؟
ستاسو جنس څه دی؟ (نارینه / ښځینه / بل)
مهرباني وکړئ ټول هغه درمل ولیکئ چې اوس یې اخلئ، یا "هیڅ" ولیکئ.
ایا تاسو کومه ناروغي یا طبي ستونزه لرئ؟
مهرباني وکړئ خپلې ناروغۍ یا طبي ستونزې ولیکئ.
ایا تاسو ته له کوم درمل نه الرجي ده؟
مهرباني وکړئ د هغو درملو نومونه ولیکئ چې تاسو ته ترې الرجي ده.
ایا تاسو زموږ د طبي ګروپ دایمي ناروغ یاست؟
نن د راتګ اصلي وجه څه ده؟ خپله مهمه نښه یا اندېښنه بیان کړئ.
دا کله پیل شو، او ایا ناڅاپه پیل شو که ورو ورو؟
نن پیل شو؛ ناڅاپه
نن پیل شو؛ ورو ورو
۲ تر ۳ ورځې مخکې پیل شو
۴ تر ۷ ورځې مخکې پیل شو
له یوې اونۍ ډېر وخت راهیسې دوام لري
بیا بیا کېږي / راځي او ځي
اوس تکلیف څومره سخت دی؟
سپک؛ احساسېږي خو ورځني کارونه نه ودروي
منځنی؛ په ورځنیو کارونو اغېز کوي
سخت؛ زه عادي کارونه نه شم کولی
ډېر سخت؛ زه سمدستي مرستې ته اړتیا لرم
ایا نن تاسو د کومې نسخې تجدید ته اړتیا لرئ؟
ایا نن تاسو د کار یا ښوونځي لپاره طبي سند ته اړتیا لرئ؟""",

    "balochi": """کوتاہیں پروفائل چارگ
بندات کنگ ءَ پیسر لہتیں جُست؛ اے گوں اسسٹنٹ شمارا گیشتر ایمنیں سلاہ دات کنت.
مرچی ءِ گندوک
مرچی شما چے سوب ءَ آتکگیت، اے بابت ءَ لہتیں کوتاہیں جُست.
دیما
سمبالگ بیت…
کلوہ بنبشتیت، جُست کنیت، یا بگوشیت کہ شما چون اِیت…
مہربانی کنیت، بُرزا دئیگ بوتگیں بٹناں گوں پسّو بدئیت.
شمئے نشانی چے اَنت؟
اے ہم نوٹ کنگ بوت؛ شما گوشت کہ شمارا {what} پکار اِنت. اپائنٹمنٹ ءِ بُک کنگ ءِ وھدا اے ہوار کنگ بیت.
نسخہ ءِ نوکی کنگ و میڈیکل سرٹیفکیٹ
میڈیکل سرٹیفکیٹ
نسخہ ءِ نوکی کنگ
شَرّ اِنت؛ شمارا {what} پکار اِنت. ڈاکٹر ءِ گندگ ءَ واستہ مہربانی کنیت، وتی ڈیش بورڈ ءَ Web Clinic Booking ءَ کارمرز کنیت.
منتوار! مرچی من شمئے چے کمک کت کناں؟ شما منا ہر چیزے ءِ جُست کت کنیت، وتی نشانیاں گوشت کنیت، یا لیب رپورٹ اپ لوڈ کت کنیت.
سرور ءَ گوں سیاد نہ بوت. مہربانی کنیت، پدا جُہد کنیت.
اے انّوں سمبالگ نہ بوت؛ مہربانی کنیت، پدا "دیما" ءَ دبئیت.
پسّو ءَ امیت ءَ گیش وھد لگگ ءَ اِنت؛ انّوں اسسٹنٹ ءِ سرا گیش بار بوت کنت. مہربانی کنیت، کمّے رند پدا جُہد کنیت.
چیزے رَد بوت. مہربانی کنیت، پدا جُہد کنیت.
ہو
نہ
اپائنٹمنٹ IHS Smart Clinic ڈیش بورڈ ءِ راہ ءَ بُک بیت. Web Clinic Booking ءَ پچ کنیت، وتی ڈاکٹر، تاریخ و گندوک ءِ رنگ ءَ گچین کنیت، پدا منّگ ءِ واستہ ہمودا وتی پیسہ دئیگ ءِ رسید ءَ اپ لوڈ کنیت. من ادا نشانیانی چارگ، دوائیانی رہشونی و شمئے دگہ جُستاں کمک کت کناں.
اپائنٹمنٹ
رَد
ایمرجنسی
چارگ
شمئے عمر چنت اِنت؟
شمئے جنس چے اِنت؟ (مرد / جن / دگہ)
مہربانی کنیت، ہما سجّہیں دوائیاں بنبشتیت کہ شما انّوں وارگ ءَ اِیت، یا "ہچ" بنبشتیت.
شمارا ہچ نادراہی یا طبی مسئلہ ہست؟
مہربانی کنیت، وتی نادراہیاں یا طبی مسئلہاں بنبشتیت.
شمارا چہ ہچ دوائے ءَ الرجی ہست؟
مہربانی کنیت، ہما دوائیانی ناماں بنبشتیت کہ چہ آیاں شمارا الرجی ہست.
شما مئے میڈیکل گروپ ءِ مدامی نادراہ اِیت؟
مرچی آیگ ءِ مزنیں سوب چے اِنت؟ وتی مزنیں نشانی یا پریشانی ءَ بگوشیت.
اے کدی بندات بوت، و اناگت بوت یا کمّ کمّ؟
مرچی بندات بوت؛ اناگت
مرچی بندات بوت؛ کمّ کمّ
2 تا 3 روچ پیسر بندات بوت
4 تا 7 روچ پیسر بندات بوت
یک ہپتگ ءَ گیش انت کہ برجاہ اِنت
بیر بیر بیت / کئیت و روت
انّوں درد چنکس سخت اِنت؟
سبک؛ مارگ بیت بلے روچی کار نہ اوشتنت
نیامی؛ روچی کاراں اثر کنگ ءَ اِنت
سخت؛ من وتی روچی کاراں کرت نہ کناں
باز سخت؛ منا ہمے دمان ءَ کمک پکار اِنت
مرچی شمارا ہچ نسخہ ءِ نوکی کنگ پکار اِنت؟
مرچی شمارا کار یا اسکول ءِ واستہ میڈیکل سرٹیفکیٹ پکار اِنت؟""",

    "hindko": """مختصر پروفائل جانچ
شروع کرنے توں پہلاں کجھ سوال؛ اس نال اسسٹنٹ تُساں کی زیادہ محفوظ مشورہ دے سکدا اے۔
اج آلی ملاقات
اج تُسیں کس وجہ نال آئے او، اس بارے کجھ مختصر سوال۔
اگے
محفوظ ہو ریا اے…
پیغام لکھو، سوال پچھو، یا دسو تُسیں کیاں محسوس کر رئے او…
مہربانی کر کے اُتے دتے بٹناں نال جواب دیو۔
تُساں نیاں علامتاں کے ہین؟
اے وی نوٹ کر لیا؛ تُساں دسیا جے تُساں کی {what} دی لوڑ اے۔ اپوائنٹمنٹ بک کردیاں اس کی شامل کیتا جاسی۔
نسخے نی تجدید تے میڈیکل سرٹیفکیٹ
میڈیکل سرٹیفکیٹ
نسخے نی تجدید
ٹھیک اے؛ تُساں کی {what} دی لوڑ اے۔ ڈاکٹر نال ملنے واسطے مہربانی کر کے اپنے ڈیش بورڈ اُتے Web Clinic Booking استعمال کرو۔
شکریہ! اج میں تُساں نی کے مدد کر سکنا آں؟ تُسیں میں کولوں کجھ وی پچھ سکنے او، اپنیاں علامتاں دس سکنے او، یا لیب رپورٹ اپ لوڈ کر سکنے او۔
سرور نال رابطہ نئیں ہو سکیا۔ مہربانی کر کے ولا کوشش کرو۔
اے ہُن محفوظ نئیں ہو سکیا؛ مہربانی کر کے ولا "اگے" دباؤ۔
جواب وچ توقع توں زیادہ ویلا لگ ریا اے؛ ہُن اسسٹنٹ اُتے زیادہ بوجھ ہو سکدا اے۔ مہربانی کر کے تھوڑی دیر بعد ولا کوشش کرو۔
کجھ غلط ہو گیا۔ مہربانی کر کے ولا کوشش کرو۔
ہاں
نئیں
اپوائنٹمنٹ IHS Smart Clinic ڈیش بورڈ راہیں بک ہوندی اے۔ Web Clinic Booking کھولو، اپنا ڈاکٹر، تاریخ تے ملاقات نا طریقہ چُنو، فیر تصدیق واسطے اوتھے اپنی ادائیگی نی رسید اپ لوڈ کرو۔ میں اِتھے علامتاں نی جانچ، دوائیاں نی رہنمائی تے تُساں نے دوجے سوالاں وچ مدد کر سکنا آں۔
اپوائنٹمنٹ
خرابی
ایمرجنسی
جائزہ
تُساں نی عمر کتنی اے؟
تُساں نی جنس کے اے؟ (مرد / زنانی / ہور)
مہربانی کر کے او ساریاں دوائیاں لکھو جیہڑیاں تُسیں ہُن لے رئے او، یا "کوئی نئیں" لکھو۔
کے تُساں کی کوئی بیماری یا طبی مسئلہ اے؟
مہربانی کر کے اپنیاں بیماریاں یا طبی مسئلے لکھو۔
کے تُساں کی کسے دوائی توں الرجی اے؟
مہربانی کر کے اُنہاں دوائیاں نے ناں لکھو جنہاں توں تُساں کی الرجی اے۔
کے تُسیں ساڈے میڈیکل گروپ نے پکے مریض او؟
اج آنے نی اصل وجہ کے اے؟ اپنی وڈی علامت یا پریشانی دسو۔
اے کدوں شروع ہویا، تے کے اچانک ہویا یا ہولی ہولی؟
اج شروع ہویا؛ اچانک
اج شروع ہویا؛ ہولی ہولی
2 توں 3 دیہاڑے پہلاں شروع ہویا
4 توں 7 دیہاڑے پہلاں شروع ہویا
اک ہفتے توں زیادہ ویلے توں جاری اے
بار بار ہوندا اے / آندا جاندا رہندا اے
ہُن تکلیف کتنی شدید اے؟
ہلکی؛ محسوس ہوندی اے پر روز نے کم نئیں رُکدے
درمیانی؛ روز نے کماں اُتے اثر پے ریا اے
شدید؛ میں عام کم نئیں کر سکنا / سکنی
بہت شدید؛ مِکی فوری مدد چاہی دی اے
کے اج تُساں کی کسے نسخے نی تجدید کرانی اے؟
کے اج تُساں کی کم یا سکول واسطے میڈیکل سرٹیفکیٹ چاہی دا اے؟""",
}

for _lang, _text in _LINES.items():
    _values = [line.strip() for line in _text.strip().split("\n")]
    if len(_values) != len(_ORDER):
        raise ValueError(f"ui_translations: {_lang} has {len(_values)} lines, expected {len(_ORDER)}")
    STATIC_UI_TRANSLATIONS[_lang] = dict(zip(_ORDER, _values))

# Brahui and Kashmiri: too few reliable written resources for fixed UI text,
# and readers of both in Pakistan read Urdu, so the popup uses Urdu while the
# assistant's chat replies are still generated in the selected language.
STATIC_UI_TRANSLATIONS["brahui"] = dict(STATIC_UI_TRANSLATIONS["urdu"])
STATIC_UI_TRANSLATIONS["kashmiri"] = dict(STATIC_UI_TRANSLATIONS["urdu"])
