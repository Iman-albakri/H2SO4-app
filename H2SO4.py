import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
import streamlit as st

st.set_page_config(page_title="حاسبة خواص حمض الكبريت", layout="centered")

MW_H2SO4 = 98.079
rho1_20, rho2_20 = 1.8305, 0.99823

w1_full = np.array([
    0.00,
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
    0.98,
    1.00,
])
rho_exp_20 = np.array([
    0.99823,
    1.0317,
    1.0661,
    1.1020,
    1.1394,
    1.1783,
    1.2185,
    1.2599,
    1.3028,
    1.3476,
    1.3951,
    1.4453,
    1.4983,
    1.5533,
    1.6105,
    1.6692,
    1.7272,
    1.7786,
    1.8144,
    1.8337,
    1.8361,
    1.8305,
])

rho_20_pchip = PchipInterpolator(w1_full, rho_exp_20)

w1_alpha = np.array(
    [0.00, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
)
alpha_vals = np.array([
    0.00021,
    0.00042,
    0.00058,
    0.00072,
    0.00079,
    0.00086,
    0.00093,
    0.00100,
    0.00106,
    0.00105,
    0.00102,
])
alpha_pchip = PchipInterpolator(w1_alpha, alpha_vals)


def calculate_properties(w1, T=20.0):
  w2 = 1.0 - w1
  rho_20 = float(rho_20_pchip(w1))
  alpha_mix = float(alpha_pchip(w1))
  rho_T = rho_20 - alpha_mix * (T - 20.0)
  rho1_T = rho1_20 - 0.00102 * (T - 20.0)
  rho_2_T = (
    999.83952 + 16.945176*T - 7.9870401e-3*T**2
    - 46.170461e-6*T**3 + 105.56302e-9*T**4 - 280.54253e-12*T**5
) / (1 + 16.897850e-3*T) / 1000.0
  rho_ideal_T = 1.0 / (w1 / rho1_T + w2 / rho2_T)
  rho_E_T = rho_T - rho_ideal_T
  g_per_L = w1 * rho_T * 1000.0
  molarity = g_per_L / MW_H2SO4
  normality = 2.0 * molarity
  molality = (w1 * 1000.0) / (MW_H2SO4 * w2) if w2 > 1e-9 else float("inf")
  return rho_T, rho_ideal_T, rho_E_T, molarity, normality, molality, g_per_L


def find_concentration(measured_rho, T=20.0):
  rho_min = calculate_properties(0.00, T)[0]
  rho_peak = calculate_properties(0.98, T)[0]
  if not (rho_min <= measured_rho <= rho_peak):
    raise ValueError(
        f"الكثافة خارج النطاق [{rho_min:.4f} - {rho_peak:.4f}] عند {T}°C"
    )
  return brentq(
      lambda w: calculate_properties(w, T)[0] - measured_rho,
      0.00,
      0.98,
      xtol=1e-8,
  )


st.title("🧪 حاسبة خواص حمض الكبريت (H₂SO₄)")
st.caption("نموذج PCHIP الحراري والتركيزي (0% - 100%)")
st.markdown("**Developed by:Dr.Iman Mostafa Albakri**")

mode = st.radio(
    "اختر طريقة الإدخال:",
    [
        "إدخال التركيز (%) ⬅ حساب الكثافة والتراكيز",
        "إدخال الكثافة (g/cm³) ⬅ حساب التركيز",
    ],
)

col1, col2 = st.columns(2)
with col2:
  temp = st.number_input(
      "درجة الحرارة (°C):", min_value=0.0, max_value=80.0, value=20.0, step=0.5
  )

with col1:
  if "التركيز" in mode.split("⬅")[0]:
    conc_in = st.number_input(
        "التركيز المئوي (%):",
        min_value=0.0,
        max_value=100.0,
        value=51.5,
        step=0.5,
    )
    w1 = conc_in / 100.0
  else:
    rho_in = st.number_input(
        "الكثافة المقاسة (g/cm³):",
        min_value=0.95,
        max_value=1.86,
        value=1.40987,
        format="%.5f",
        step=0.001,
    )
    try:
      w1 = find_concentration(rho_in, temp)
    except ValueError as e:
      st.error(str(e))
      st.stop()

rho_mix, rho_ideal, rho_E, molarity, normality, molality, g_per_L = (
    calculate_properties(w1, temp)
)

st.divider()
st.caption("@ Dr.Albakri")
c1, c2, c3 = st.columns(3)
c1.metric("التركيز المئوي", f"{w1*100:.2f} %")
c2.metric("الكثافة الفعلية (ρ)", f"{rho_mix:.5f} g/cm³")
c3.metric("الكثافة الفائضة (ρᴱ)", f"+{rho_E:.5f} g/cm³")

c4, c5, c6 = st.columns(3)
c4.metric("المولارية (M)", f"{molarity:.3f} mol/L")
c5.metric("العيارية (N)", f"{normality:.3f} eq/L")
c6.metric(
    "المولالية (m)",
    "∞" if molality == float("inf") else f"{molality:.3f} mol/kg",
)

# الرسم البياني
w1_fine = np.linspace(0.0, 1.0, 300)
rho_mix_fine = np.array([calculate_properties(w, temp)[0] for w in w1_fine])
rho_ideal_fine = np.array([calculate_properties(w, temp)[1] for w in w1_fine])

fig, ax = plt.subplots(figsize=(8, 5), dpi=130)
ax.plot(
    w1_fine,
    rho_mix_fine,
    color="#1f77b4",
    lw=2.2,
    label=f"PCHIP Model ({temp}°C)",
)
ax.plot(
    w1_fine,
    rho_ideal_fine,
    color="#7f7f7f",
    ls="--",
    lw=1.8,
    label="Ideal Density",
)
ax.fill_between(
    w1_fine, rho_ideal_fine, rho_mix_fine, color="#1f77b4", alpha=0.15
)
ax.scatter([w1], [rho_mix], color="#d62728", s=120, marker="*", zorder=6)
ax.plot([w1, w1], [rho_ideal, rho_mix], color="#d62728", lw=2.0)
ax.set_title(f"$\\mathrm{{H_2SO_4}}$ Density Profile at {temp}°C")
ax.set_xlabel("Mass Fraction ($w_1$)")
ax.set_ylabel("Density (g/cm$^3$)")
ax.grid(True, ls=":", alpha=0.6)
ax.legend(loc="upper left")
st.pyplot(fig)
with st.expander("📘 لماذا اخترنا حمض الكبريتيك (H₂SO₄)؟ وكيف نفهم المنحنيات وخوارزمية PCHIP؟"):
    st.markdown("""
<div dir="rtl" style="text-align: right; line-height: 1.9; font-size: 16px;">

<p><b>لماذا نختار حمض الكبريتيك (H₂SO₄) كنموذج لدراسة نمذجة المحاليل الكيميائية؟ وكيف نفهم المنحنيات والرياضيات خلف التطبيق؟</b> 🧪📊</p>

<p>عندما نتعلم النمذجة الرياضية والحاسوبية في الكيمياء التطبيقية وتقانة عمليات التصنيع، لا نختار مثالاً سهلاً، بل نختار نظاماً "عصياً" يختبر دقة الأدوات الرياضية؛ وهذا بالضبط سبب اختيارنا <b>لمحلول حمض الكبريتيك (H₂SO₄)</b> عبر كامل نطاق التركيز من 0% إلى 100%:</p>

<p>1️⃣ <b>سلوك فيزيائي غير مثالي وشديد التعقيد:</b> بسبب التفاعلات الأيونية القوية والترابط الهيدروجيني الحاد بين جزيئات الحمض والماء، يتقلص الحجم الكلي عند الخلط، مما يجعل كثافة المحلول أعلى بكثير مما نتوقعه بالحساب البسيط.</p>

<p>2️⃣ <b>ذروة حادة وانعطاف عند 98%:</b> على عكس أغلب المحاليل التي تزداد كثافتها باستمرار مع التركيز، تصل كثافة حمض الكبريتيك إلى قيمة عظمى (1.8361 g/cm³ عند 20°C) عند تركيز 98% تقريباً، ثم <b>تبدأ بالانخفاض</b> نحو الحمض النقي (100%). هذه النقطة الحادة تربك المعادلات التقليدية.</p>

<hr>

<p><b>📈 ماذا تعني الخطوط المرسومة في الرسم البياني للحاسبة؟</b></p>

<p>🔹 <b>منحنى الكثافة الفعلية (Actual Density):</b> هو القيم الحقيقية المقاسة عملياً والمستوفاة رياضياً للمحلول عند درجة الحرارة المختارة، وهو يأخذ بعين الاعتبار كل التفاعلات الجزيئية والتقلص الحجمي.</p>

<p>🔹 <b>منحنى الكثافة المثالية (Ideal Density):</b> يمثل الكثافة النظرية التي كنا سنحصل عليها لو افترضنا أن خلط الحمض مع الماء لا يصاحبه أي تغير في الحجم (أي مجرد جمع جبري لحجوم المكونات النقية).</p>

<p>🔹 <b>المنطقة المظللة بين المنحنيين – الكثافة الفائضة (Excess Density):</b> هي الفرق بين الكثافة الفعلية والمثالية. هذه المساحة ليست مجرد رقم، بل هي "بصمة فيزيائية" تقيس شدة الترابط الهيدروجيني والتأين في المحلول.</p>

<p>⭐ <b>النجمة الحمراء:</b> تحدد موقع نقطة التشغيل الحالية التي أدخلتها (التركيز أو الكثافة المقاسة عند درجة الحرارة المحددة) لتعرف فوراً أين تقع على المنحنى.</p>

<hr>

<p><b>💡 لماذا استخدمنا خوارزمية PCHIP بدلاً من كثيرات الحدود التقليدية؟</b></p>

<p>في النماذج التقليدية (مثل معادلة Redlich–Kister ذات الدرجات العالية)، حين نجبر معادلة واحدة على المرور بكل النقاط التجريبية، تظهر <b>تذبذبات وتموجات غير فيزيائية</b> عند أطراف المجال (قرب 0% و100%)، وهي ظاهرة رياضية تُعرف بظاهرة رونج (Runge's Phenomenon).</p>

<p>هنا يأتي دور <b>خوارزمية PCHIP (الاستيفاء التكعيبي التقطيعي لهرميت المحافظ على الرتابة)</b>:</p>
<ul style="padding-right: 20px;">
  <li>تقسم البيانات إلى فترات صغيرة وتربط كل نقطتين متتاليتين بمعادلة تكعيبية مستقلة.</li>
  <li><b>تضمن عدم وجود أي تموجات أو تجاوز للقمم (No Overshooting)</b>؛ فهي تراقب اتجاه البيانات، وعندما تصل إلى قمة 98% تضبط ميل المماس عند الصفر تماماً فينعطف المنحنى بهدوء وبدقة فيزيائية متناهية.</li>
</ul>

<p>باختصار: هذه الأداة تجمع بين <b>الدقة التجريبية</b> و<b>الاستقرار الرياضي</b> لحساب الكثافة، المولارية، العيارية، والمولالية في الاتجاهين المباشر والعكسي (من التركيز إلى الكثافة والعكس).</p>

<p><b>جربوا التطبيق وتابعوا تغيّر شكل المنحنى مع رفع درجة الحرارة!</b></p>

</div>
""", unsafe_allow_html=True)
