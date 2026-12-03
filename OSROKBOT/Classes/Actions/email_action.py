import os
import smtplib
import time
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from Actions.action import Action
from dotenv import load_dotenv


class SendEmailAction(Action):
    def __init__(self, delay=0.1, subject="Captcha detected", body=" ", to_email="", from_email=None,
                 from_password=None, smtp_server="smtp.gmail.com", smtp_port=587, retard=0):
        load_dotenv()
        self.subject = subject
        self.body = body
        self.to_email = to_email or os.getenv("EMAIL")
        self.from_email = from_email or os.getenv("SMTP_FROM_EMAIL")
        self.from_password = from_password or os.getenv("SMTP_APP_PASSWORD")
        self.smtp_server = smtp_server
        self.smtp_port = smtp_port
        self.delay = delay
        self.retard = retard

    def execute(self):
        if not all((self.from_email, self.from_password, self.to_email)):
            raise ValueError("Configure SMTP_FROM_EMAIL, SMTP_APP_PASSWORD and EMAIL for the email action.")
        time.sleep(self.delay)
        msg = MIMEMultipart()
        msg["From"] = self.from_email
        msg["To"] = self.to_email
        msg["Subject"] = self.subject + " " + time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        msg.attach(MIMEText(self.body, "plain"))

        with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
            server.starttls()
            server.login(self.from_email, self.from_password)
            server.sendmail(self.from_email, self.to_email, msg.as_string())
        return True
