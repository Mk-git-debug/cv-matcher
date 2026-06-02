import streamlit as st
import requests

st.set_page_config(page_title="CV Matcher", layout="wide")
st.title("CV Matcher")
st.markdown("Ladda upp en jobbannons och flera CV:n för att ranka kandidaterna.")

job_file = st.file_uploader("Jobbannons (PDF)", type="pdf")
cv_files = st.file_uploader("CV:n (PDF)", type="pdf", accept_multiple_files=True)

if st.button("Matcha") and job_file and cv_files:
    with st.spinner("Analyserar..."):
        files = [("job_ad", (job_file.name, job_file, "application/pdf"))]
        for cv in cv_files:
            files.append(("cvs", (cv.name, cv, "application/pdf")))

        response = requests.post("http://127.0.0.1:8000/match", files=files)

    if response.status_code == 200:
        data = response.json()
        st.subheader(f"Jobb: {data['job_title']}")

        for i, r in enumerate(data["ranking"], 1):
            with st.expander(f"#{i} {r['candidate_name']} — {r['score']}/100"):
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Matchande skills**")
                    st.write(", ".join(r["matching_skills"]))
                with col2:
                    st.markdown("**Saknade skills**")
                    st.write(", ".join(r["missing_skills"]))
                st.markdown("**Förklaring**")
                st.write(r["explanation"])
    else:
        st.error(f"Fel: {response.text}")