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
