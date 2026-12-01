from pathlib import Path
from datetime import date, timedelta
import json
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
FEATURES = ['WaitingDays', 'AppointmentWeekday', 'BookingWeekday']
DAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
st.set_page_config(page_title='SlotSense AI', page_icon='📅', layout='wide')

@st.cache_resource
def load_model():
    model = joblib.load(ROOT / 'slotsense_model.pkl')
    threshold = float(joblib.load(ROOT / 'slotsense_threshold.pkl'))
    if not 0 <= threshold <= 1:
        raise ValueError('Invalid classification threshold.')
    return model, threshold

def predict(frame):
    model, threshold = load_model()
    scores = model.predict_proba(frame[FEATURES])[:, list(model.classes_).index(1)]
    return scores, threshold

def features_from_dates(booked, appointment):
    return pd.DataFrame({'WaitingDays': (appointment - booked).dt.days,
                         'AppointmentWeekday': appointment.dt.day_name(),
                         'BookingWeekday': booked.dt.day_name()})

st.sidebar.title('📅 SlotSense AI')
st.sidebar.caption('Appointment intelligence | Academic prototype')
page = st.sidebar.radio('Navigation', ['Overview', 'AI Risk Predictor', 'Bulk Predictions', 'Business Impact', 'Responsible AI'])
st.sidebar.divider()
st.sidebar.caption('Historical Brazilian healthcare data • Not for clinical decisions')

if page == 'Overview':
    st.title('Appointment overview')
    st.caption('Historical dataset analysis · not live appointment data')
    stats = json.loads((ROOT / 'overview.json').read_text())
    a,b,c,d = st.columns(4)
    a.metric('Appointments', f"{stats['total']:,}")
    b.metric('Attended', f"{stats['attended']:,}")
    c.metric('No-shows', f"{stats['missed']:,}")
    d.metric('No-show rate', f"{stats['rate']:.1f}%")
    a,b = st.columns(2)
    with a:
        st.subheader('Attendance distribution')
        st.bar_chart(pd.DataFrame({'Appointments': [stats['attended'], stats['missed']]}, index=['Attended', 'No-show']))
    with b:
        st.subheader('No-show rate by appointment day (%)')
        st.bar_chart(pd.DataFrame({'No-show rate (%)': pd.Series(stats['weekday'])}).reindex(DAYS).dropna())
    st.subheader('No-show rate by booking lead time (%)')
    st.bar_chart(pd.DataFrame({'No-show rate (%)': pd.Series(stats['waiting'])}).reindex(['Same day','1–7 days','8–14 days','15–30 days','31+ days']).dropna())
    st.caption('Aggregates computed from the supplied CSV after excluding negative ages and negative waiting days. Associations do not establish causality.')

elif page == 'AI Risk Predictor':
    st.title('AI no-show predictor')
    st.write('Estimate attendance risk from booking timing and prioritise supportive reminders.')
    with st.form('single'):
        a,b = st.columns(2)
        booked = a.date_input('Booking date', value=date.today())
        appointment = b.date_input('Appointment date', value=date.today()+timedelta(days=7))
        go = st.form_submit_button('Predict no-show risk', type='primary')
    if go:
        if appointment < booked:
            st.error('Appointment date cannot be earlier than the booking date.')
        else:
            try:
                x = features_from_dates(pd.Series([pd.Timestamp(booked)]), pd.Series([pd.Timestamp(appointment)]))
                scores, threshold = predict(x)
                risk = float(scores[0])
                a,b,c = st.columns(3)
                a.metric('Estimated no-show score', f'{risk:.1%}')
                b.metric('Reminder threshold', f'{threshold:.1%}')
                c.metric('Waiting days', int(x.iloc[0]['WaitingDays']))
                st.progress(risk)
                if risk >= threshold:
                    st.warning('Prioritise a reminder or confirmation request.')
                else:
                    st.success('Standard booking workflow; routine reminders can still be sent.')
                st.caption('Model score, not a guaranteed or calibrated probability. Never deny or deprioritise care based on this score.')
                st.dataframe(x, hide_index=True)
            except Exception as exc:
                st.error(f'Model could not run. Check that both Colab exports are present and library versions match. Details: {exc}')

elif page == 'Bulk Predictions':
    st.title('Bulk booking analysis')
    st.write('Use a CSV with two columns: ScheduledDay and AppointmentDay (YYYY-MM-DD). Do not include patient names, IDs or medical details.')
    st.download_button('Download sample CSV', (ROOT / 'sample_bookings.csv').read_bytes(), 'sample_bookings.csv', 'text/csv')
    upload = st.file_uploader('Upload booking CSV', type='csv')
    if upload is not None:
        try:
            raw = pd.read_csv(upload)
            if not {'ScheduledDay','AppointmentDay'}.issubset(raw.columns):
                raise ValueError('Missing ScheduledDay or AppointmentDay column.')
            if raw.empty:
                raise ValueError('CSV contains no bookings.')
            booked = pd.to_datetime(raw['ScheduledDay'], format='%Y-%m-%d', errors='coerce')
            appointment = pd.to_datetime(raw['AppointmentDay'], format='%Y-%m-%d', errors='coerce')
            if booked.isna().any() or appointment.isna().any() or (appointment < booked).any():
                raise ValueError('Every row must contain valid YYYY-MM-DD dates, with appointment on or after booking.')
            x = features_from_dates(booked, appointment)
            scores, threshold = predict(x)
            out = raw[['ScheduledDay','AppointmentDay']].copy()
            out.insert(0, 'BookingRow', range(1, len(out)+1))
            out['WaitingDays'] = x['WaitingDays']
            out['NoShowScorePercent'] = (scores*100).round(2)
            out['RecommendedAction'] = ['Prioritise reminder' if p >= threshold else 'Standard workflow' for p in scores]
            a,b = st.columns(2)
            a.metric('Bookings analysed', len(out))
            b.metric('Reminders prioritised', int((scores >= threshold).sum()))
            out = out.sort_values('NoShowScorePercent', ascending=False)
            st.dataframe(out, hide_index=True, use_container_width=True)
            st.download_button('Download prediction results', out.to_csv(index=False), 'slotsense_predictions.csv', 'text/csv')
        except Exception as exc:
            st.error(str(exc))

elif page == 'Business Impact':
    st.title('Business impact simulator')
    st.caption('Hypothetical scenario, not measured results. Revenue assumes payment only for attended bookings.')
    a,b = st.columns(2)
    n = a.number_input('Monthly appointments', min_value=0, value=1000, step=100)
    fee = b.number_input('Revenue per attended appointment (₹)', min_value=0, value=500, step=50)
    baseline = st.slider('Current no-show rate (%)', 0, 100, 20)
    reduction = st.slider('Assumed relative no-show reduction (%)', 0, 100, 25)
    cost = st.number_input('Monthly intervention costs (₹)', min_value=0, value=2000, step=100)
    missed = n*baseline/100
    recovered = missed*reduction/100
    gross = recovered*fee
    a,b,c = st.columns(3)
    a.metric('Revenue at risk', f'₹{missed*fee:,.0f}')
    b.metric('Potential revenue recovery', f'₹{gross:,.0f}')
    c.metric('Net monthly impact', f'₹{gross-cost:,.0f}')
    st.metric('Potential recovered appointments per month', f'{recovered:,.1f}')
    st.caption('Excludes other variable costs. Pilot testing is necessary to establish whether reminders actually reduce no-shows.')

else:
    st.title('Responsible AI')
    st.info('This is an educational prototype, not a clinically validated decision system.')
    st.markdown('''**Privacy:** Only booking dates are needed for predictions. Do not upload identifiable or sensitive patient records to this demo.

**Fairness:** Age, gender, disability and medical conditions are excluded from prediction inputs. This does not guarantee fairness; compare error rates across groups using the notebook.

**Explainability:** The model uses lead time and booking/appointment weekdays. These are predictive associations, not proven causes.

**Accountability:** Staff must review recommendations; never refuse an appointment based on a prediction.

**Deployment:** Validate performance on local data before production use. Review applicable DPDP Act requirements, security, access controls and data retention with qualified staff.

**Limitations:** Historical Brazilian records may not represent current Indian healthcare settings. Prediction scores may be uncalibrated; false alerts and missed no-shows are possible.''')
