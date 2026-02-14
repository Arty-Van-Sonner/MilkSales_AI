from smtplib import SMTP_SSL
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
import os
import sys

addressFROM = "ganj_steel@mail.ru"
addressTo = "volgin.as@gazprom-neft.ru"  

filepath = "E:\\sail\\1Cv81111.zip.001"

#Каталог из которого будем брать файлы 
directory = 'E:\\sail' 

#Получаем список файлов в переменную files 
files = os.listdir(directory) 

for item in files:
    filepath = directory + '\\' + item
    basename = os.path.basename(filepath)
    # Compose attachment
    part = MIMEBase('application', "octet-stream")
    part.set_payload(open(filepath,"rb").read() )
    encoders.encode_base64(part)
    part.add_header('Content-Disposition', 'attachment; filename="%s"' % basename)
    # Compose message
    msg = MIMEMultipart()
    msg['From'] = addressFROM
    msg['To'] = addressTo
    msg.attach(part)
    
    # Send mail
    smtp = SMTP_SSL()
    smtp.connect('smtp.mail.ru')
    smtp.login(addressFROM, 'O6iD3pbaCSxmHWQScgtO')
    smtp.sendmail(addressFROM, addressTo, msg.as_string())
    smtp.quit()
    
sys.exit

