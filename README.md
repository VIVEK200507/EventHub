EventHub – Event Management System

EventHub is a full-featured, Flask-based event management system that enables users to discover, register for, and manage events, while allowing organizers to create and oversee events efficiently.

The system is designed with a clean UI, secure authentication, and role-based access, making it suitable for academic projects, portfolios, and real-world use cases.
live url: https://eventhub-jwer.onrender.com

🚀 Features
👤 User Management

User registration and login

Role-based access (User / Organizer)

Secure password hashing

Personalized user dashboards

📅 Event Management

Create, view, update, and delete events

Event categorization and search

Event registration and cancellation

Attendee tracking

Event status management (Active / Cancelled / Completed)

🎨 User Interface

Responsive UI using Bootstrap 5

Mobile-friendly design

Interactive dashboards

Client-side form validation

🛠️ Technology Stack
Layer	Technology
Backend	Flask 2.3.3
Database	SQLAlchemy + SQLite
Authentication	Flask-Login
Frontend	HTML5, CSS3, JavaScript, Bootstrap 5
Icons	Font Awesome 6
📦 Installation & Setup
1️⃣ Clone the Repository
git clone <repository-url>
cd event-management

2️⃣ Create & Activate Virtual Environment
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

3️⃣ Install Dependencies
pip install -r requirements.txt

4️⃣ Configure Environment Variables (Optional)

Create a .env file:

SECRET_KEY=your-secret-key
DATABASE_URL=sqlite:///event_management.db

5️⃣ Run the Application
python app.py

6️⃣ Access the App

Open your browser and visit:

http://localhost:5000

📁 Project Structure
event-management/
├── app.py                     # Main Flask application
├── config.py                  # App configuration
├── requirements.txt           # Dependencies
├── README.md                  # Documentation
├── templates/                 # HTML templates
│   ├── base.html
│   ├── index.html
│   ├── login.html
│   ├── register.html
│   ├── events.html
│   ├── event_detail.html
│   ├── create_event.html
│   ├── edit_event.html
│   ├── user_dashboard.html
│   └── organizer_dashboard.html
└── static/
    ├── css/
    │   └── style.css
    └── js/
        └── main.js

🗄️ Database Models
👤 User

id

username

email

password_hash

first_name, last_name

is_organizer

created_at

📅 Event

id

title

description

date, time

location

max_attendees

price

category

status

organizer_id

📝 EventRegistration

id

user_id

event_id

registration_date

status

🧑‍💻 Usage Guide
👥 For Users

Register and log in

Browse or search events

Register for events

Manage registrations from dashboard

Cancel registrations if required

🧑‍🏫 For Organizers

Register as an organizer

Create and publish events

Edit or delete events

Monitor registrations

Manage attendees

🔐 Security Features

Password hashing (Werkzeug)

CSRF protection

ORM-based SQL injection prevention

Secure session handling

Input validation

🔮 Future Enhancements

Email notifications

Event image uploads

Online payments

Reviews & ratings

Social media sharing

Advanced filters

Analytics dashboard

REST API for mobile apps


⭐ If you like this project, don’t forget to star the repository!
