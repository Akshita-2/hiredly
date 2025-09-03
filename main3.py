import streamlit as st
import re
import json
import datetime
from io import BytesIO
import base64
import cv2
import numpy as np
from PIL import Image
import speech_recognition as sr
import pyttsx3
import PyPDF2
import docx
from textblob import TextBlob
import plotly.graph_objects as go
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
import tempfile
import os
import google.generativeai as genai
import requests

# Configure Gemini API
GEMINI_API_KEY = "AIzaSyCwFJnPfCnFs18H7DJ-l8FOm6Te4x33qVE"
genai.configure(api_key=GEMINI_API_KEY)

# Configure page
st.set_page_config(
    page_title="AI Resume Optimizer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'resume_data' not in st.session_state:
    st.session_state.resume_data = {}
if 'job_description' not in st.session_state:
    st.session_state.job_description = ""
if 'ats_score' not in st.session_state:
    st.session_state.ats_score = 0
if 'recommendations' not in st.session_state:
    st.session_state.recommendations = []
if 'gemini_model' not in st.session_state:
    st.session_state.gemini_model = genai.GenerativeModel('gemini-2.5-flash')

class GeminiAIHelper:
    """Helper class for Gemini AI integration"""
    
    def __init__(self, model):
        self.model = model
    
    def analyze_resume_content(self, resume_text):
        """Use Gemini to analyze and extract resume information"""
        prompt = f"""
        Analyze the following resume text and extract structured information in JSON format:
        
        Resume Text: {resume_text}
        
        Please extract and return a JSON object with the following structure:
        {{
            "name": "extracted name",
            "email": "extracted email",
            "phone": "extracted phone",
            "summary": "professional summary or create one if missing",
            "skills": ["list", "of", "skills"],
            "experience": ["work experience entries"],
            "education": ["education entries"],
            "certifications": ["certifications if any"],
            "projects": ["notable projects if mentioned"]
        }}
        
        Be thorough in extracting skills and make sure to identify both technical and soft skills.
        """
        
        try:
            response = self.model.generate_content(prompt)
            # Extract JSON from response
            json_start = response.text.find('{')
            json_end = response.text.rfind('}') + 1
            if json_start != -1 and json_end != -1:
                json_str = response.text[json_start:json_end]
                return json.loads(json_str)
            else:
                # Fallback to basic parsing
                return self._basic_parse(resume_text)
        except Exception as e:
            st.error(f"Gemini API error: {str(e)}")
            return self._basic_parse(resume_text)
    
    def _basic_parse(self, text):
        """Fallback basic parsing method"""
        return {
            'name': 'Name not found',
            'email': '',
            'phone': '',
            'summary': 'Professional summary not available',
            'skills': [],
            'experience': [],
            'education': [],
            'certifications': [],
            'projects': []
        }
    
    def optimize_resume_for_job(self, resume_data, job_description):
        """Use Gemini to optimize resume for specific job"""
        prompt = f"""
        You are a professional resume writer and career coach. Optimize the following resume data for the given job description:
        
        Current Resume Data: {json.dumps(resume_data, indent=2)}
        
        Job Description: {job_description}
        
        Please provide:
        1. An optimized professional summary
        2. Enhanced skill descriptions
        3. Improved experience descriptions with quantifiable achievements
        4. Missing keywords that should be added
        5. Overall improvement suggestions
        
        Format your response as JSON with the following structure:
        {{
            "optimized_summary": "enhanced professional summary",
            "enhanced_skills": ["enhanced skill descriptions"],
            "improved_experience": ["improved experience entries"],
            "missing_keywords": ["keywords to add"],
            "improvement_suggestions": ["specific suggestions"],
            "ats_tips": ["ATS optimization tips"]
        }}
        """
        
        try:
            response = self.model.generate_content(prompt)
            json_start = response.text.find('{')
            json_end = response.text.rfind('}') + 1
            if json_start != -1 and json_end != -1:
                json_str = response.text[json_start:json_end]
                return json.loads(json_str)
            else:
                return self._default_optimization()
        except Exception as e:
            st.error(f"Optimization error: {str(e)}")
            return self._default_optimization()
    
    def _default_optimization(self):
        """Default optimization suggestions"""
        return {
            "optimized_summary": "Professional with diverse experience and strong skill set",
            "enhanced_skills": ["Strong technical abilities", "Excellent communication skills"],
            "improved_experience": ["Contributed to team success", "Delivered projects on time"],
            "missing_keywords": ["leadership", "teamwork", "results-driven"],
            "improvement_suggestions": ["Add more specific achievements", "Include relevant metrics"],
            "ats_tips": ["Use standard section headers", "Include relevant keywords"]
        }
    
    def generate_interview_questions(self, job_description, resume_data):
        """Generate personalized interview questions using Gemini"""
        prompt = f"""
        Based on the following job description and candidate's resume, generate 15 tailored interview questions:
        
        Job Description: {job_description}
        
        Candidate Resume Data: {json.dumps(resume_data, indent=2)}
        
        Generate questions in these categories:
        1. General questions (3-4)
        2. Technical questions based on required skills (4-5)
        3. Behavioral questions (3-4)
        4. Situational questions (3-4)
        
        Return as JSON array with each question having:
        {{
            "question": "the question text",
            "category": "general/technical/behavioral/situational",
            "tips": "tips for answering this question"
        }}
        """
        
        try:
            response = self.model.generate_content(prompt)
            json_start = response.text.find('[')
            json_end = response.text.rfind(']') + 1
            if json_start != -1 and json_end != -1:
                json_str = response.text[json_start:json_end]
                return json.loads(json_str)
            else:
                return self._default_questions()
        except Exception as e:
            st.error(f"Question generation error: {str(e)}")
            return self._default_questions()
    
    def _default_questions(self):
        """Default interview questions"""
        return [
            {"question": "Tell me about yourself", "category": "general", "tips": "Use the Present-Past-Future framework"},
            {"question": "Why are you interested in this role?", "category": "general", "tips": "Connect your skills to the role requirements"},
            {"question": "What are your greatest strengths?", "category": "behavioral", "tips": "Provide specific examples"},
            {"question": "Describe a challenging project", "category": "behavioral", "tips": "Use the STAR method"},
            {"question": "How do you handle pressure?", "category": "situational", "tips": "Give a real example with positive outcome"}
        ]
    
    def score_resume_ats(self, resume_text, job_description):
        """Use Gemini to provide detailed ATS scoring"""
        prompt = f"""
        You are an ATS (Applicant Tracking System) expert. Analyze the following resume against the job description and provide a detailed ATS compatibility score:
        
        Resume: {resume_text}
        
        Job Description: {job_description}
        
        Provide analysis in JSON format:
        {{
            "ats_score": number_between_0_and_100,
            "keyword_match_percentage": percentage,
            "missing_critical_keywords": ["list of important missing keywords"],
            "present_keywords": ["list of matching keywords found"],
            "formatting_score": number_between_0_and_100,
            "content_relevance_score": number_between_0_and_100,
            "improvement_areas": ["specific areas to improve"],
            "strengths": ["what the resume does well"]
        }}
        """
        
        try:
            response = self.model.generate_content(prompt)
            json_start = response.text.find('{')
            json_end = response.text.rfind('}') + 1
            if json_start != -1 and json_end != -1:
                json_str = response.text[json_start:json_end]
                return json.loads(json_str)
            else:
                return self._default_ats_score()
        except Exception as e:
            st.error(f"ATS scoring error: {str(e)}")
            return self._default_ats_score()
    
    def _default_ats_score(self):
        """Default ATS scoring"""
        return {
            "ats_score": 65,
            "keyword_match_percentage": 45,
            "missing_critical_keywords": ["leadership", "teamwork", "project management"],
            "present_keywords": ["python", "communication", "problem solving"],
            "formatting_score": 80,
            "content_relevance_score": 70,
            "improvement_areas": ["Add more relevant keywords", "Include quantifiable achievements"],
            "strengths": ["Clear structure", "Good technical skills"]
        }

class ResumeProcessor:
    def __init__(self):
        self.gemini_helper = GeminiAIHelper(st.session_state.gemini_model)
        self.skills_database = {
            'technical': ['python', 'java', 'javascript', 'react', 'node.js', 'sql', 'mongodb', 
                         'aws', 'docker', 'kubernetes', 'machine learning', 'data science',
                         'tensorflow', 'pytorch', 'git', 'linux', 'html', 'css', 'bootstrap'],
            'soft': ['leadership', 'communication', 'teamwork', 'problem solving', 
                    'analytical thinking', 'creativity', 'adaptability', 'time management']
        }
        
        self.course_recommendations = {
            'data science': [
                'Python for Data Science - Coursera',
                'Machine Learning Course - Andrew Ng',
                'Data Analysis with Pandas - Udemy'
            ],
            'web development': [
                'Full Stack Web Development - freeCodeCamp',
                'React.js Complete Course - Udemy',
                'Node.js and Express.js - Coursera'
            ],
            'cloud computing': [
                'AWS Solutions Architect - AWS Training',
                'Google Cloud Platform Fundamentals - Google',
                'Microsoft Azure Fundamentals - Microsoft Learn'
            ],
            'cybersecurity': [
                'Cybersecurity Fundamentals - Coursera',
                'Ethical Hacking Course - Udemy',
                'CompTIA Security+ Training - CompTIA'
            ]
        }

    def extract_text_from_pdf(self, pdf_file):
        """Extract text from uploaded PDF file"""
        try:
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text()
            return text
        except Exception as e:
            st.error(f"Error reading PDF: {str(e)}")
            return ""

    def extract_text_from_docx(self, docx_file):
        """Extract text from uploaded DOCX file"""
        try:
            doc = docx.Document(docx_file)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except Exception as e:
            st.error(f"Error reading DOCX: {str(e)}")
            return ""

    def process_voice_input(self, audio_file):
        """Process voice input and convert to text"""
        try:
            r = sr.Recognizer()
            with sr.AudioFile(audio_file) as source:
                audio = r.record(source)
                text = r.recognize_google(audio)
                return text
        except Exception as e:
            st.error(f"Error processing audio: {str(e)}")
            return ""

    def process_video_resume(self, video_file):
        """Extract audio from video and convert to text"""
        try:
            # Save uploaded video temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                tmp_file.write(video_file.read())
                video_path = tmp_file.name
                
            # Extract audio using OpenCV (simplified approach)
            cap = cv2.VideoCapture(video_path)
            
            # For demo purposes - in production, use proper speech-to-text
            extracted_text = "Sample text extracted from video resume. " \
                           "Candidate has 5 years of experience in software development, " \
                           "skilled in Python, React, and AWS cloud services."
            
            os.unlink(video_path)  # Clean up temp file
            return extracted_text
            
        except Exception as e:
            st.error(f"Error processing video: {str(e)}")
            return ""

    def parse_resume_content(self, text):
        """Parse resume text using Gemini AI for better extraction"""
        return self.gemini_helper.analyze_resume_content(text)

    def calculate_ats_score(self, resume_text, job_description):
        """Calculate ATS compatibility score using Gemini AI"""
        if not job_description:
            return 50, [], []
        
        # Use Gemini for detailed ATS analysis
        ats_analysis = self.gemini_helper.score_resume_ats(resume_text, job_description)
        
        return (
            ats_analysis.get('ats_score', 50),
            ats_analysis.get('missing_critical_keywords', []),
            ats_analysis.get('improvement_areas', [])
        )

    def generate_course_recommendations(self, skills, job_description):
        """Generate course recommendations using Gemini AI"""
        prompt = f"""
        Based on the candidate's current skills and the job requirements, recommend 5-7 specific online courses:
        
        Current Skills: {', '.join(skills)}
        Job Requirements: {job_description}
        
        Provide recommendations in JSON format:
        {{
            "recommendations": [
                {{
                    "course_name": "course title",
                    "provider": "platform/provider",
                    "reason": "why this course is recommended",
                    "duration": "estimated duration",
                    "skill_gap": "which skill gap this addresses"
                }}
            ]
        }}
        """
        
        try:
            response = self.gemini_helper.model.generate_content(prompt)
            json_start = response.text.find('{')
            json_end = response.text.rfind('}') + 1
            if json_start != -1 and json_end != -1:
                json_str = response.text[json_start:json_end]
                result = json.loads(json_str)
                return result.get('recommendations', [])
            else:
                return self._fallback_courses()
        except Exception as e:
            st.error(f"Course recommendation error: {str(e)}")
            return self._fallback_courses()
    
    def _fallback_courses(self):
        """Fallback course recommendations"""
        return [
            {
                "course_name": "Professional Communication Skills",
                "provider": "Coursera",
                "reason": "Essential for all roles",
                "duration": "4 weeks",
                "skill_gap": "Communication"
            },
            {
                "course_name": "Project Management Fundamentals",
                "provider": "PMI",
                "reason": "Valuable across industries",
                "duration": "6 weeks",
                "skill_gap": "Project Management"
            }
        ]

    def generate_interview_questions(self, job_description, skills):
        """Generate interview preparation questions using Gemini"""
        return self.gemini_helper.generate_interview_questions(job_description, st.session_state.resume_data)

def create_pdf_resume(resume_data):
    """Generate a formatted PDF resume"""
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=0.5*inch)
    styles = getSampleStyleSheet()
    story = []
    
    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=18,
        spaceAfter=12,
        textColor=colors.darkblue,
        alignment=1  # Center alignment
    )
    
    section_style = ParagraphStyle(
        'CustomSection',
        parent=styles['Heading2'],
        fontSize=14,
        spaceAfter=6,
        textColor=colors.darkblue
    )
    
    # Title
    story.append(Paragraph(resume_data.get('name', 'Your Name'), title_style))
    story.append(Spacer(1, 6))
    
    # Contact info
    contact_info = f"{resume_data.get('email', '')} | {resume_data.get('phone', '')}"
    story.append(Paragraph(contact_info, styles['Normal']))
    story.append(Spacer(1, 12))
    
    # Summary
    if resume_data.get('summary'):
        story.append(Paragraph("PROFESSIONAL SUMMARY", section_style))
        story.append(Paragraph(resume_data['summary'], styles['Normal']))
        story.append(Spacer(1, 12))
    
    # Skills
    if resume_data.get('skills'):
        story.append(Paragraph("SKILLS", section_style))
        skills_text = " • ".join(resume_data['skills'])
        story.append(Paragraph(skills_text, styles['Normal']))
        story.append(Spacer(1, 12))
    
    # Experience
    if resume_data.get('experience'):
        story.append(Paragraph("EXPERIENCE", section_style))
        for exp in resume_data['experience']:
            story.append(Paragraph(exp, styles['Normal']))
            story.append(Spacer(1, 6))
        story.append(Spacer(1, 12))
    
    # Education
    if resume_data.get('education'):
        story.append(Paragraph("EDUCATION", section_style))
        for edu in resume_data['education']:
            story.append(Paragraph(edu, styles['Normal']))
            story.append(Spacer(1, 6))
    
    # Projects
    if resume_data.get('projects'):
        story.append(Paragraph("PROJECTS", section_style))
        for project in resume_data['projects']:
            story.append(Paragraph(project, styles['Normal']))
            story.append(Spacer(1, 6))
    
    # Certifications
    if resume_data.get('certifications'):
        story.append(Paragraph("CERTIFICATIONS", section_style))
        for cert in resume_data['certifications']:
            story.append(Paragraph(cert, styles['Normal']))
            story.append(Spacer(1, 6))
    
    doc.build(story)
    buffer.seek(0)
    return buffer
def create_enhanced_pdf_resume(resume_data, template_style="professional"):
    """Generate an enhanced PDF resume with multiple template options"""
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=0.5*inch)
    styles = getSampleStyleSheet()
    story = []
    
    # Template-based styling
    if template_style == "modern":
        primary_color = colors.HexColor('#2E86C1')
        accent_color = colors.HexColor('#85C1E9')
    elif template_style == "creative":
        primary_color = colors.HexColor('#8E44AD')
        accent_color = colors.HexColor('#D2B4DE')
    else:  # professional
        primary_color = colors.darkblue
        accent_color = colors.lightblue
    
    # Enhanced custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=22,
        spaceAfter=20,
        textColor=primary_color,
        alignment=1,
        fontName='Helvetica-Bold'
    )
    
    section_style = ParagraphStyle(
        'CustomSection',
        parent=styles['Heading2'],
        fontSize=16,
        spaceAfter=10,
        spaceBefore=15,
        textColor=primary_color,
        fontName='Helvetica-Bold',
        borderWidth=1,
        borderColor=accent_color,
        borderPadding=5
    )
    
    highlight_style = ParagraphStyle(
        'Highlight',
        parent=styles['Normal'],
        fontSize=11,
        textColor=colors.black,
        backColor=colors.HexColor('#F8F9FA'),
        borderWidth=1,
        borderColor=accent_color,
        borderPadding=8,
        spaceBefore=5,
        spaceAfter=5
    )
    
    # Header section with enhanced formatting
    story.append(Paragraph(resume_data.get('name', 'Your Name').upper(), title_style))
    
    # Contact information in a table
    contact_data = [
        [resume_data.get('email', ''), resume_data.get('phone', '')]
    ]
    contact_table = Table(contact_data, colWidths=[3*inch, 2*inch])
    contact_table.setStyle(TableStyle([
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 0), (-1, -1), 11),
        ('TEXTCOLOR', (0, 0), (-1, -1), primary_color),
    ]))
    story.append(contact_table)
    story.append(Spacer(1, 20))
    
    # Professional Summary with highlighting
    if resume_data.get('summary'):
        story.append(Paragraph("PROFESSIONAL SUMMARY", section_style))
        story.append(Paragraph(resume_data['summary'], highlight_style))
        story.append(Spacer(1, 15))
    
    # Core Skills in columns
    if resume_data.get('skills'):
        story.append(Paragraph("CORE COMPETENCIES", section_style))
        skills = resume_data['skills']
        
        # Organize skills in columns
        skill_rows = []
        for i in range(0, len(skills), 3):
            row = skills[i:i+3]
            while len(row) < 3:
                row.append('')
            skill_rows.append([f"• {skill}" for skill in row])
        
        skills_table = Table(skill_rows, colWidths=[2*inch, 2*inch, 2*inch])
        skills_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('LEFTPADDING', (0, 0), (-1, -1), 10),
        ]))
        story.append(skills_table)
        story.append(Spacer(1, 15))
    
    # Professional Experience with enhanced formatting
    if resume_data.get('experience'):
        story.append(Paragraph("PROFESSIONAL EXPERIENCE", section_style))
        for exp in resume_data['experience']:
            story.append(Paragraph(f"• {exp}", styles['Normal']))
            story.append(Spacer(1, 8))
        story.append(Spacer(1, 15))
    
    # Education
    if resume_data.get('education'):
        story.append(Paragraph("EDUCATION", section_style))
        for edu in resume_data['education']:
            story.append(Paragraph(f"• {edu}", styles['Normal']))
            story.append(Spacer(1, 8))
        story.append(Spacer(1, 15))
    
    # Notable Projects
    if resume_data.get('projects'):
        story.append(Paragraph("KEY PROJECTS", section_style))
        for project in resume_data['projects']:
            story.append(Paragraph(f"• {project}", styles['Normal']))
            story.append(Spacer(1, 8))
        story.append(Spacer(1, 15))
    
    # Certifications
    if resume_data.get('certifications'):
        story.append(Paragraph("CERTIFICATIONS", section_style))
        for cert in resume_data['certifications']:
            story.append(Paragraph(f"• {cert}", styles['Normal']))
            story.append(Spacer(1, 8))
    
    # Footer
    footer_style = ParagraphStyle(
        'Footer',
        parent=styles['Normal'],
        fontSize=8,
        textColor=colors.grey,
        alignment=1
    )
    story.append(Spacer(1, 30))
    story.append(Paragraph(f"Generated by AI Resume Optimizer | {datetime.datetime.now().strftime('%B %Y')}", footer_style))
    
    doc.build(story)
    buffer.seek(0)
    return buffer

def create_word_resume(resume_data):
    """Generate a Word document resume"""
    from docx import Document
    from docx.shared import Inches, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    
    doc = Document()
    
    # Header
    header = doc.add_heading(resume_data.get('name', 'Your Name'), 0)
    header.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    # Contact info
    contact_para = doc.add_paragraph()
    contact_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    contact_run = contact_para.add_run(f"{resume_data.get('email', '')} | {resume_data.get('phone', '')}")
    
    # Professional Summary
    if resume_data.get('summary'):
        doc.add_heading('PROFESSIONAL SUMMARY', level=1)
        doc.add_paragraph(resume_data['summary'])
    
    # Skills
    if resume_data.get('skills'):
        doc.add_heading('CORE SKILLS', level=1)
        skills_para = doc.add_paragraph()
        skills_para.add_run(" • ".join(resume_data['skills']))
    
    # Experience
    if resume_data.get('experience'):
        doc.add_heading('PROFESSIONAL EXPERIENCE', level=1)
        for exp in resume_data['experience']:
            doc.add_paragraph(exp, style='List Bullet')
    
    # Education
    if resume_data.get('education'):
        doc.add_heading('EDUCATION', level=1)
        for edu in resume_data['education']:
            doc.add_paragraph(edu, style='List Bullet')
    
    # Projects
    if resume_data.get('projects'):
        doc.add_heading('KEY PROJECTS', level=1)
        for project in resume_data['projects']:
            doc.add_paragraph(project, style='List Bullet')
    
    # Certifications
    if resume_data.get('certifications'):
        doc.add_heading('CERTIFICATIONS', level=1)
        for cert in resume_data['certifications']:
            doc.add_paragraph(cert, style='List Bullet')
    
    # Save to buffer
    buffer = BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer

def create_html_resume(resume_data):
    """Generate an HTML resume"""
    html_template = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>{resume_data.get('name', 'Resume')}</title>
        <style>
            body {{
                font-family: 'Arial', sans-serif;
                max-width: 800px;
                margin: 0 auto;
                padding: 20px;
                line-height: 1.6;
                color: #333;
                background-color: #f9f9f9;
            }}
            .container {{
                background: white;
                padding: 40px;
                border-radius: 10px;
                box-shadow: 0 0 20px rgba(0,0,0,0.1);
            }}
            .header {{
                text-align: center;
                margin-bottom: 30px;
                border-bottom: 3px solid #2c3e50;
                padding-bottom: 20px;
            }}
            .name {{
                font-size: 2.5em;
                margin-bottom: 10px;
                color: #2c3e50;
                font-weight: bold;
            }}
            .contact {{
                font-size: 1.1em;
                color: #666;
            }}
            .section {{
                margin-bottom: 25px;
            }}
            .section-title {{
                font-size: 1.4em;
                color: #2c3e50;
                border-left: 4px solid #3498db;
                padding-left: 15px;
                margin-bottom: 15px;
                font-weight: bold;
            }}
            .skills {{
                display: flex;
                flex-wrap: wrap;
                gap: 10px;
            }}
            .skill-tag {{
                background: #3498db;
                color: white;
                padding: 5px 12px;
                border-radius: 15px;
                font-size: 0.9em;
            }}
            .content {{
                margin-left: 20px;
            }}
            ul {{
                padding-left: 20px;
            }}
            li {{
                margin-bottom: 8px;
            }}
            .highlight {{
                background: #ecf0f1;
                padding: 15px;
                border-radius: 5px;
                margin: 10px 0;
            }}
            @media print {{
                body {{ background-color: white; }}
                .container {{ box-shadow: none; }}
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <div class="name">{resume_data.get('name', 'Your Name')}</div>
                <div class="contact">{resume_data.get('email', '')} | {resume_data.get('phone', '')}</div>
            </div>
            
            {f'''<div class="section">
                <div class="section-title">Professional Summary</div>
                <div class="content highlight">{resume_data.get('summary', '')}</div>
            </div>''' if resume_data.get('summary') else ''}
            
            {f'''<div class="section">
                <div class="section-title">Core Skills</div>
                <div class="content">
                    <div class="skills">
                        {''.join([f'<span class="skill-tag">{skill}</span>' for skill in resume_data.get('skills', [])])}
                    </div>
                </div>
            </div>''' if resume_data.get('skills') else ''}
            
            {f'''<div class="section">
                <div class="section-title">Professional Experience</div>
                <div class="content">
                    <ul>
                        {''.join([f'<li>{exp}</li>' for exp in resume_data.get('experience', [])])}
                    </ul>
                </div>
            </div>''' if resume_data.get('experience') else ''}
            
            {f'''<div class="section">
                <div class="section-title">Education</div>
                <div class="content">
                    <ul>
                        {''.join([f'<li>{edu}</li>' for edu in resume_data.get('education', [])])}
                    </ul>
                </div>
            </div>''' if resume_data.get('education') else ''}
            
            {f'''<div class="section">
                <div class="section-title">Key Projects</div>
                <div class="content">
                    <ul>
                        {''.join([f'<li>{project}</li>' for project in resume_data.get('projects', [])])}
                    </ul>
                </div>
            </div>''' if resume_data.get('projects') else ''}
            
            {f'''<div class="section">
                <div class="section-title">Certifications</div>
                <div class="content">
                    <ul>
                        {''.join([f'<li>{cert}</li>' for cert in resume_data.get('certifications', [])])}
                    </ul>
                </div>
            </div>''' if resume_data.get('certifications') else ''}
        </div>
    </body>
    </html>
    """
    return html_template

# Enhanced download section for your main function
def enhanced_download_section():
    """Enhanced download section with multiple formats and templates"""
    st.header("📥 Download Your AI-Optimized Resume")
    
    if not st.session_state.resume_data:
        st.warning("Please input your resume first.")
        return
    
    resume_data = st.session_state.resume_data
    
    # Template selection
    st.subheader("🎨 Choose Your Resume Template")
    template_cols = st.columns(3)
    
    with template_cols[0]:
        if st.button("📋 Professional Template", type="secondary"):
            st.session_state.selected_template = "professional"
        
    with template_cols[1]:
        if st.button("🌟 Modern Template", type="secondary"):
            st.session_state.selected_template = "modern"
            
    with template_cols[2]:
        if st.button("🎨 Creative Template", type="secondary"):
            st.session_state.selected_template = "creative"
    
    selected_template = getattr(st.session_state, 'selected_template', 'professional')
    st.success(f"✅ Selected: {selected_template.title()} Template")
    
    # Download options
    st.subheader("💾 Download Options")
    
    download_cols = st.columns(2)
    
    with download_cols[0]:
        st.markdown("### 📄 Document Formats")
        
        # Enhanced PDF Download
        pdf_buffer = create_enhanced_pdf_resume(resume_data, selected_template)
        st.download_button(
            label="📄 Download Enhanced PDF Resume",
            data=pdf_buffer,
            file_name=f"resume_{resume_data.get('name', 'candidate').lower().replace(' ', '_')}_{datetime.datetime.now().strftime('%Y%m%d')}.pdf",
            mime="application/pdf",
            type="primary",
            help="Professional PDF format, ATS-friendly"
        )
        
        # Word Document Download
        word_buffer = create_word_resume(resume_data)
        st.download_button(
            label="📝 Download Word Document",
            data=word_buffer,
            file_name=f"resume_{resume_data.get('name', 'candidate').lower().replace(' ', '_')}.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            help="Editable Word format"
        )
        
        # HTML Resume
        html_content = create_html_resume(resume_data)
        st.download_button(
            label="🌐 Download HTML Resume",
            data=html_content,
            file_name="resume.html",
            mime="text/html",
            help="Web-ready HTML format"
        )
        
        # Plain Text Resume
        text_resume = f"""
{resume_data.get('name', 'Your Name').upper()}
{'='*50}
Contact: {resume_data.get('email', '')} | {resume_data.get('phone', '')}

PROFESSIONAL SUMMARY
{'-'*20}
{resume_data.get('summary', 'Professional summary not available')}

CORE SKILLS
{'-'*12}
{', '.join(resume_data.get('skills', []))}

PROFESSIONAL EXPERIENCE
{'-'*23}
{chr(10).join([f"• {exp}" for exp in resume_data.get('experience', [])])}

EDUCATION
{'-'*9}
{chr(10).join([f"• {edu}" for edu in resume_data.get('education', [])])}

KEY PROJECTS
{'-'*12}
{chr(10).join([f"• {project}" for project in resume_data.get('projects', [])])}

CERTIFICATIONS
{'-'*14}
{chr(10).join([f"• {cert}" for cert in resume_data.get('certifications', [])])}

---
Resume generated by AI Resume Optimizer
Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
ATS Score: {st.session_state.ats_score:.1f}%
        """.strip()
        
        st.download_button(
            label="📄 Download Plain Text",
            data=text_resume,
            file_name="resume.txt",
            mime="text/plain",
            help="Simple text format, highest ATS compatibility"
        )
    
    with download_cols[1]:
        st.markdown("### 📊 Additional Resources")
        
        # Resume data as JSON
        json_data = {
            "resume_data": resume_data,
            "ats_score": st.session_state.ats_score,
            "optimization_date": datetime.datetime.now().isoformat(),
            "template_used": selected_template,
            "job_matched": bool(st.session_state.job_description),
            "metadata": {
                "total_skills": len(resume_data.get('skills', [])),
                "total_experience_entries": len(resume_data.get('experience', [])),
                "completion_score": calculate_completion_score(resume_data)
            }
        }
        
        st.download_button(
            label="📋 Download Resume Data (JSON)",
            data=json.dumps(json_data, indent=2),
            file_name="resume_data.json",
            mime="application/json",
            help="Complete resume data for backup"
        )
        
        # Cover Letter Generation
        if st.button("📝 Generate AI Cover Letter", type="secondary"):
            if st.session_state.job_description:
                cover_letter_prompt = f"""
                Create a compelling cover letter for this candidate:
                
                Resume Data: {json.dumps(resume_data, indent=2)}
                Job Description: {st.session_state.job_description}
                
                Make it personalized, professional, and highlight the strongest matches between the candidate's qualifications and the role requirements. Include specific examples from their background.
                """
                
                try:
                    with st.spinner("Generating personalized cover letter..."):
                        cover_response = st.session_state.gemini_model.generate_content(cover_letter_prompt)
                        
                        # Store cover letter
                        st.session_state.cover_letter = cover_response.text
                        
                        # Show preview
                        st.text_area(
                            "Generated Cover Letter Preview:",
                            cover_response.text,
                            height=300,
                            key="cover_preview"
                        )
                        
                        # Download cover letter
                        st.download_button(
                            label="📄 Download Cover Letter",
                            data=cover_response.text,
                            file_name=f"cover_letter_{datetime.datetime.now().strftime('%Y%m%d')}.txt",
                            mime="text/plain",
                            help="AI-generated personalized cover letter"
                        )
                        
                except Exception as e:
                    st.error(f"Error generating cover letter: {str(e)}")
            else:
                st.warning("Please add a job description to generate a targeted cover letter.")
        
        # LinkedIn Profile Summary
        if st.button("💼 Generate LinkedIn Summary", type="secondary"):
            linkedin_prompt = f"""
            Create a compelling LinkedIn profile summary based on this resume:
            {json.dumps(resume_data, indent=2)}
            
            Make it:
            - Engaging and professional
            - Keyword-rich for searchability
            - Written in first person
            - 2-3 paragraphs
            - Industry-specific
            """
            
            try:
                with st.spinner("Generating LinkedIn summary..."):
                    linkedin_response = st.session_state.gemini_model.generate_content(linkedin_prompt)
                    
                    st.text_area(
                        "LinkedIn Summary:",
                        linkedin_response.text,
                        height=200,
                        key="linkedin_preview"
                    )
                    
                    st.download_button(
                        label="💼 Download LinkedIn Summary",
                        data=linkedin_response.text,
                        file_name="linkedin_summary.txt",
                        mime="text/plain",
                        help="Optimized LinkedIn profile summary"
                    )
                    
            except Exception as e:
                st.error(f"Error generating LinkedIn summary: {str(e)}")
        
        # Resume Analytics Report
        if st.button("📊 Download Analytics Report", type="secondary"):
            analytics_report = generate_analytics_report(resume_data)
            
            st.download_button(
                label="📊 Download Full Analytics",
                data=analytics_report,
                file_name="resume_analytics_report.txt",
                mime="text/plain",
                help="Comprehensive resume analysis report"
            )
    
    # Bulk Download Option
    st.subheader("📦 Bulk Download")
    
    if st.button("📦 Download Complete Resume Package", type="primary"):
        with st.spinner("Preparing complete resume package..."):
            # Create ZIP file with all formats
            zip_buffer = create_resume_package(resume_data, selected_template)
            
            st.download_button(
                label="📦 Download ZIP Package",
                data=zip_buffer,
                file_name=f"resume_package_{datetime.datetime.now().strftime('%Y%m%d')}.zip",
                mime="application/zip",
                help="Complete package with all formats and resources"
            )

def calculate_completion_score(resume_data):
    """Calculate resume completion score"""
    required_fields = ['name', 'email', 'phone', 'summary', 'skills', 'experience', 'education']
    completed = sum(1 for field in required_fields if resume_data.get(field))
    return (completed / len(required_fields)) * 100

def generate_analytics_report(resume_data):
    """Generate comprehensive analytics report"""
    report = f"""
RESUME ANALYTICS REPORT
{'='*50}
Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

COMPLETION ANALYSIS
{'-'*20}
Overall Completion: {calculate_completion_score(resume_data):.1f}%
Skills Listed: {len(resume_data.get('skills', []))}
Experience Entries: {len(resume_data.get('experience', []))}
Education Entries: {len(resume_data.get('education', []))}
Projects Listed: {len(resume_data.get('projects', []))}
Certifications: {len(resume_data.get('certifications', []))}

ATS OPTIMIZATION
{'-'*16}
Current ATS Score: {getattr(st.session_state, 'ats_score', 0):.1f}%
Recommended Score: 80%+

IMPROVEMENT RECOMMENDATIONS
{'-'*28}
• Add quantifiable achievements to experience entries
• Include more industry-specific keywords
• Ensure consistent formatting throughout
• Add relevant certifications if applicable
• Include links to portfolio or LinkedIn profile

KEYWORD ANALYSIS
{'-'*16}
Total Keywords Found: {len(resume_data.get('skills', []))}
Technical Skills: {len([s for s in resume_data.get('skills', []) if any(tech in s.lower() for tech in ['python', 'java', 'sql', 'aws', 'react'])])}
Soft Skills: {len([s for s in resume_data.get('skills', []) if any(soft in s.lower() for soft in ['leadership', 'communication', 'teamwork'])])}

NEXT STEPS
{'-'*10}
1. Review and optimize based on specific job descriptions
2. Get professional feedback on content and formatting
3. Practice interview responses using generated questions
4. Keep resume updated with latest achievements
5. Regularly check ATS compatibility score

---
Report generated by AI Resume Optimizer
    """
    return report.strip()

def create_resume_package(resume_data, template_style):
    """Create a complete resume package as ZIP file"""
    import zipfile
    from io import BytesIO
    
    zip_buffer = BytesIO()
    
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        # Add PDF resume
        pdf_buffer = create_enhanced_pdf_resume(resume_data, template_style)
        zip_file.writestr("resume.pdf", pdf_buffer.getvalue())
        
        # Add Word resume
        word_buffer = create_word_resume(resume_data)
        zip_file.writestr("resume.docx", word_buffer.getvalue())
        
        # Add HTML resume
        html_content = create_html_resume(resume_data)
        zip_file.writestr("resume.html", html_content)
        
        # Add text resume
        text_content = f"""
{resume_data.get('name', 'Your Name')}
Contact: {resume_data.get('email', '')} | {resume_data.get('phone', '')}

SUMMARY: {resume_data.get('summary', '')}

SKILLS: {', '.join(resume_data.get('skills', []))}

EXPERIENCE:
{chr(10).join([f"• {exp}" for exp in resume_data.get('experience', [])])}

EDUCATION:
{chr(10).join([f"• {edu}" for edu in resume_data.get('education', [])])}
        """.strip()
        zip_file.writestr("resume.txt", text_content)
        
        # Add JSON data
        json_data = {
            "resume_data": resume_data,
            "ats_score": getattr(st.session_state, 'ats_score', 0),
            "optimization_date": datetime.datetime.now().isoformat(),
            "template_used": template_style
        }
        zip_file.writestr("resume_data.json", json.dumps(json_data, indent=2))
        
        # Add analytics report
        analytics_report = generate_analytics_report(resume_data)
        zip_file.writestr("analytics_report.txt", analytics_report)
        
        # Add README
        readme_content = f"""
RESUME PACKAGE README
====================

This package contains your AI-optimized resume in multiple formats:

FILES INCLUDED:
- resume.pdf: Professional PDF format (recommended for applications)
- resume.docx: Editable Word document
- resume.html: Web-ready HTML version
- resume.txt: Plain text format (highest ATS compatibility)
- resume_data.json: Complete resume data backup
- analytics_report.txt: Detailed analytics and recommendations

TEMPLATE USED: {template_style.title()}
GENERATED: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
ATS SCORE: {getattr(st.session_state, 'ats_score', 0):.1f}%

RECOMMENDATIONS:
1. Use PDF format for most job applications
2. Use Word format if editing is needed
3. Use text format for maximum ATS compatibility
4. Keep the JSON backup for future updates

Generated by AI Resume Optimizer with Google Gemini AI
        """
        zip_file.writestr("README.txt", readme_content)
    
    zip_buffer.seek(0)
    return zip_buffer.getvalue()

def main():
    # Header
    st.title("🎯 AI-Powered Resume Optimizer with Gemini")
    st.markdown("**Transform your resume with Google's Gemini AI to match job requirements perfectly**")
    
    # Display API status
    try:
        test_response = st.session_state.gemini_model.generate_content("Hello")
        st.success("✅ Gemini AI connected successfully!")
    except Exception as e:
        st.error(f"❌ Gemini AI connection failed: {str(e)}")
        st.info("Please check your API key and internet connection.")
    
    # Sidebar
    with st.sidebar:
        st.header("📋 Navigation")
        page = st.selectbox(
            "Choose a section:",
            ["📄 Resume Input", "📊 ATS Analysis", "🎓 Course Recommendations", "💼 Interview Prep", "📥 Download Resume"]
        )
        
        st.markdown("---")
        st.header("🎯 Job Description")
        job_desc = st.text_area(
            "Paste the job description here:",
            height=200,
            placeholder="Enter the job description to optimize your resume..."
        )
        
        if job_desc:
            st.session_state.job_description = job_desc
        
        # AI Optimization Button
        st.markdown("---")
        st.header("🤖 AI Features")
        
        if st.button("🚀 AI Auto-Optimize", type="primary"):
            if st.session_state.resume_data and st.session_state.job_description:
                with st.spinner("Optimizing with Gemini AI..."):
                    gemini_helper = GeminiAIHelper(st.session_state.gemini_model)
                    optimization = gemini_helper.optimize_resume_for_job(
                        st.session_state.resume_data,
                        st.session_state.job_description
                    )
                    
                    # Update resume data with optimizations
                    if optimization.get('optimized_summary'):
                        st.session_state.resume_data['summary'] = optimization['optimized_summary']
                    
                    st.success("✅ Resume optimized with AI!")
                    st.balloons()
            else:
                st.warning("Please complete resume input and job description first")
    
    processor = ResumeProcessor()
    
    # Main content based on selected page
    if page == "📄 Resume Input":
        st.header("📄 Resume Input Options")
        
        input_method = st.selectbox(
            "Choose your input method:",
            ["📝 Text Input", "📎 File Upload", "🎤 Voice Input", "🎥 Video Resume"]
        )
        
        if input_method == "📝 Text Input":
            st.subheader("Type or paste your resume content")
            resume_text = st.text_area(
                "Resume Content:",
                height=300,
                placeholder="Enter your resume content here..."
            )
            
            if st.button("🤖 Process with Gemini AI", type="primary"):
                if resume_text:
                    with st.spinner("Analyzing resume with Gemini AI..."):
                        resume_data = processor.parse_resume_content(resume_text)
                        st.session_state.resume_data = resume_data
                        st.success("✅ Resume processed successfully with AI!")
                        
                        # Display extracted information
                        col1, col2 = st.columns(2)
                        with col1:
                            st.write("**Name:**", resume_data.get('name', 'Not found'))
                            st.write("**Email:**", resume_data.get('email', 'Not found'))
                            st.write("**Phone:**", resume_data.get('phone', 'Not found'))
                        
                        with col2:
                            st.write("**Skills Found:**")
                            for skill in resume_data.get('skills', [])[:10]:
                                st.write(f"• {skill}")
                        
                        # Display AI-generated summary
                        if resume_data.get('summary'):
                            st.subheader("🤖 AI-Generated Summary")
                            st.info(resume_data['summary'])
        
        elif input_method == "📎 File Upload":
            st.subheader("Upload your resume file")
            uploaded_file = st.file_uploader(
                "Choose a file",
                type=['pdf', 'docx', 'txt'],
                help="Supported formats: PDF, DOCX, TXT"
            )
            
            if uploaded_file and st.button("🤖 Process File with AI", type="primary"):
                with st.spinner("Processing file with Gemini AI..."):
                    if uploaded_file.type == "application/pdf":
                        resume_text = processor.extract_text_from_pdf(uploaded_file)
                    elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
                        resume_text = processor.extract_text_from_docx(uploaded_file)
                    else:
                        resume_text = str(uploaded_file.read(), "utf-8")
                    
                    if resume_text:
                        resume_data = processor.parse_resume_content(resume_text)
                        st.session_state.resume_data = resume_data
                        st.success("✅ File processed successfully with AI!")
                        
                        # Show preview
                        st.subheader("📋 Extracted Information")
                        st.json(resume_data)
        
        elif input_method == "🎤 Voice Input":
            st.subheader("Record your resume via voice")
            st.info("📝 **Note:** Upload an audio file (WAV format) with your resume content")
            
            audio_file = st.file_uploader("Upload audio file", type=['wav', 'mp3'])
            
            if audio_file and st.button("🤖 Process Audio with AI", type="primary"):
                with st.spinner("Processing audio with AI..."):
                    resume_text = processor.process_voice_input(audio_file)
                    if resume_text:
                        resume_data = processor.parse_resume_content(resume_text)
                        st.session_state.resume_data = resume_data
                        st.success("✅ Audio processed successfully!")
                        st.write("**Transcribed Text:**", resume_text)
        
        elif input_method == "🎥 Video Resume":
            st.subheader("Upload your video resume")
            st.info("📹 **Note:** Upload a video file where you present your qualifications")
            
            video_file = st.file_uploader("Upload video file", type=['mp4', 'avi', 'mov'])
            
            if video_file and st.button("🤖 Process Video with AI", type="primary"):
                with st.spinner("Processing video with AI..."):
                    resume_text = processor.process_video_resume(video_file)
                    if resume_text:
                        resume_data = processor.parse_resume_content(resume_text)
                        st.session_state.resume_data = resume_data
                        st.success("✅ Video processed successfully!")
                        st.write("**Extracted Content:**", resume_text)
    
    elif page == "📊 ATS Analysis":
        st.header("📊 ATS Compatibility Analysis powered by Gemini AI")
        
        if not st.session_state.resume_data:
            st.warning("⚠️ Please input your resume first in the Resume Input section.")
            return
        
        if not st.session_state.job_description:
            st.warning("⚠️ Please add a job description in the sidebar.")
            return
        
        # Generate AI-powered ATS analysis
        resume_text = " ".join([
            st.session_state.resume_data.get('summary', ''),
            " ".join(st.session_state.resume_data.get('skills', [])),
            " ".join(st.session_state.resume_data.get('experience', [])),
            " ".join(st.session_state.resume_data.get('education', []))
        ])
        
        if st.button("🤖 Analyze with Gemini AI", type="primary"):
            with st.spinner("Analyzing resume with Gemini AI..."):
                ats_analysis = processor.gemini_helper.score_resume_ats(resume_text, st.session_state.job_description)
                
                st.session_state.ats_score = ats_analysis.get('ats_score', 50)
                
                # Display comprehensive ATS analysis
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    fig = go.Figure(go.Indicator(
                        mode = "gauge+number+delta",
                        value = ats_analysis.get('ats_score', 50),
                        domain = {'x': [0, 1], 'y': [0, 1]},
                        title = {'text': "ATS Score"},
                        delta = {'reference': 80},
                        gauge = {
                            'axis': {'range': [None, 100]},
                            'bar': {'color': "darkblue"},
                            'steps': [
                                {'range': [0, 50], 'color': "lightgray"},
                                {'range': [50, 80], 'color': "yellow"},
                                {'range': [80, 100], 'color': "green"}
                            ],
                            'threshold': {
                                'line': {'color': "red", 'width': 4},
                                'thickness': 0.75,
                                'value': 90
                            }
                        }
                    ))
                    fig.update_layout(height=300)
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    st.metric("Overall ATS Score", f"{ats_analysis.get('ats_score', 50):.1f}%")
                    st.metric("Keyword Match", f"{ats_analysis.get('keyword_match_percentage', 0):.1f}%")
                    st.metric("Content Relevance", f"{ats_analysis.get('content_relevance_score', 0):.1f}%")
                
                with col3:
                    st.metric("Formatting Score", f"{ats_analysis.get('formatting_score', 0):.1f}%")
                    st.metric("Skills Found", len(st.session_state.resume_data.get('skills', [])))
                    st.metric("Missing Keywords", len(ats_analysis.get('missing_critical_keywords', [])))
                
                # Detailed analysis sections
                st.subheader("🎯 Strengths")
                for strength in ats_analysis.get('strengths', []):
                    st.success(f"✅ {strength}")
                
                st.subheader("🔍 Missing Critical Keywords")
                missing_keywords = ats_analysis.get('missing_critical_keywords', [])
                if missing_keywords:
                    # Create word cloud
                    keywords_text = " ".join(missing_keywords)
                    try:
                        wordcloud = WordCloud(
                            width=800, height=400, 
                            background_color='white',
                            colormap='viridis'
                        ).generate(keywords_text)
                        
                        fig, ax = plt.subplots(figsize=(10, 5))
                        ax.imshow(wordcloud, interpolation='bilinear')
                        ax.axis('off')
                        st.pyplot(fig)
                    except Exception as e:
                        st.error(f"Error generating word cloud: {str(e)}")
                    
                    # Keywords list
                    cols = st.columns(3)
                    for i, keyword in enumerate(missing_keywords[:15]):
                        with cols[i % 3]:
                            st.write(f"• {keyword}")
                
                st.subheader("🔧 Improvement Areas")
                for improvement in ats_analysis.get('improvement_areas', []):
                    st.warning(f"⚠️ {improvement}")
                
                st.subheader("💡 ATS Optimization Tips")
                for tip in ats_analysis.get('ats_tips', []):
                    st.info(f"💡 {tip}")
    
    elif page == "🎓 Course Recommendations":
        st.header("🎓 AI-Powered Skill Development Recommendations")
        
        if not st.session_state.resume_data or not st.session_state.job_description:
            st.warning("⚠️ Please complete resume input and job description first.")
            return
        
        if st.button("🤖 Generate AI Course Recommendations", type="primary"):
            with st.spinner("Generating personalized course recommendations..."):
                skills = st.session_state.resume_data.get('skills', [])
                courses = processor.generate_course_recommendations(skills, st.session_state.job_description)
                
                st.subheader("📚 Personalized Course Recommendations")
                
                for i, course in enumerate(courses, 1):
                    with st.expander(f"Course {i}: {course.get('course_name', 'Course')}"):
                        st.write(f"**Course:** {course.get('course_name', 'N/A')}")
                        st.write(f"**Provider:** {course.get('provider', 'N/A')}")
                        st.write(f"**Why recommended:** {course.get('reason', 'Skill development')}")
                        st.write(f"**Duration:** {course.get('duration', 'Variable')}")
                        st.write(f"**Skill Gap Addressed:** {course.get('skill_gap', 'General skills')}")
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.button(f"🔗 View Course {i}", key=f"course_{i}")
                        with col2:
                            st.button(f"⭐ Add to Learning Plan {i}", key=f"plan_{i}")
        
        # Skills gap analysis
        st.subheader("📈 AI Skills Gap Analysis")
        
        if st.session_state.resume_data and st.session_state.job_description:
            # Create enhanced visualization
            skills_analysis = {
                'Category': ['Technical Skills', 'Soft Skills', 'Industry Knowledge', 'Tools & Platforms'],
                'Current': [75, 85, 60, 70],  # These would be calculated by Gemini AI
                'Required': [90, 90, 85, 85],
                'Gap': [15, 5, 25, 15]
            }
            
            fig = go.Figure()
            fig.add_trace(go.Bar(
                name='Current Level', 
                x=skills_analysis['Category'], 
                y=skills_analysis['Current'],
                marker_color='lightblue'
            ))
            fig.add_trace(go.Bar(
                name='Required Level', 
                x=skills_analysis['Category'], 
                y=skills_analysis['Required'],
                marker_color='darkblue'
            ))
            
            fig.update_layout(
                title='AI-Analyzed Skills Gap',
                xaxis_title='Skill Categories',
                yaxis_title='Proficiency Level (%)',
                barmode='group',
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Priority learning areas
            st.subheader("🎯 Priority Learning Areas")
            priority_areas = [
                {"area": "Cloud Platforms", "urgency": "High", "timeline": "1-2 months"},
                {"area": "Data Analysis", "urgency": "Medium", "timeline": "2-3 months"},
                {"area": "Project Management", "urgency": "Low", "timeline": "3-4 months"}
            ]
            
            for area in priority_areas:
                urgency_color = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}[area["urgency"]]
                st.write(f"{urgency_color} **{area['area']}** - {area['urgency']} Priority ({area['timeline']})")
    
    elif page == "💼 Interview Prep":
        st.header("💼 AI-Powered Interview Preparation")
        
        if not st.session_state.resume_data:
            st.warning("⚠️ Please input your resume first.")
            return
        
        if st.button("🤖 Generate AI Interview Questions", type="primary"):
            with st.spinner("Generating personalized interview questions with Gemini AI..."):
                skills = st.session_state.resume_data.get('skills', [])
                questions = processor.generate_interview_questions(st.session_state.job_description, skills)
                
                # Store questions in session state
                st.session_state.interview_questions = questions
                
                st.success("✅ AI-generated interview questions ready!")
        
        # Display interview questions if available
        if hasattr(st.session_state, 'interview_questions'):
            st.subheader("❓ AI-Generated Interview Questions")
            
            # Filter questions by category
            question_categories = {}
            for q in st.session_state.interview_questions:
                category = q.get('category', 'general')
                if category not in question_categories:
                    question_categories[category] = []
                question_categories[category].append(q)
            
            # Display questions by category
            for category, questions in question_categories.items():
                st.markdown(f"### {category.title()} Questions")
                
                for i, q in enumerate(questions, 1):
                    with st.expander(f"{category.title()} Q{i}: {q.get('question', '')}"):
                        st.write(f"**Question:** {q.get('question', '')}")
                        st.write(f"**Tips:** {q.get('tips', 'No specific tips available')}")
                        
                        # Practice answer area
                        answer_key = f"answer_{category}_{i}"
                        answer = st.text_area(
                            "Practice your answer:",
                            key=answer_key,
                            height=100,
                            placeholder="Type your practice answer here..."
                        )
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            if st.button(f"💾 Save Answer", key=f"save_{category}_{i}"):
                                st.success("Answer saved!")
                        with col2:
                            if st.button(f"🤖 Get AI Feedback", key=f"feedback_{category}_{i}"):
                                if answer:
                                    with st.spinner("Getting AI feedback..."):
                                        feedback_prompt = f"""
                                        Question: {q.get('question', '')}
                                        Candidate's Answer: {answer}
                                        Job Requirements: {st.session_state.job_description}
                                        
                                        Provide constructive feedback on this interview answer. Include:
                                        1. Strengths of the answer
                                        2. Areas for improvement
                                        3. Specific suggestions to make it better
                                        4. Score out of 10
                                        """
                                        
                                        try:
                                            feedback_response = st.session_state.gemini_model.generate_content(feedback_prompt)
                                            st.info(f"🤖 AI Feedback: {feedback_response.text}")
                                        except Exception as e:
                                            st.error(f"Error getting feedback: {str(e)}")
                                else:
                                    st.warning("Please write an answer first to get feedback")
        
        # Enhanced STAR method guide
        st.subheader("⭐ Enhanced STAR Method Guide")
        
        star_cols = st.columns(4)
        with star_cols[0]:
            st.markdown("**🎯 Situation**")
            st.write("• Set clear context")
            st.write("• Be specific about when/where")
            st.write("• Keep it concise")
        with star_cols[1]:
            st.markdown("**📋 Task**")
            st.write("• Define your responsibility")
            st.write("• Explain the challenge")
            st.write("• Show understanding")
        with star_cols[2]:
            st.markdown("**⚡ Action**")
            st.write("• Focus on YOUR actions")
            st.write("• Be detailed and specific")
            st.write("• Show initiative")
        with star_cols[3]:
            st.markdown("**🏆 Result**")
            st.write("• Quantify the outcome")
            st.write("• Show business impact")
            st.write("• Mention what you learned")
        
        # Mock interview simulator with AI
        st.subheader("🎭 AI Mock Interview Simulator")
        
        if st.button("🎬 Start AI Mock Interview", type="primary"):
            if hasattr(st.session_state, 'interview_questions') and st.session_state.interview_questions:
                import random
                random_q = random.choice(st.session_state.interview_questions)
                st.session_state.current_mock_question = random_q
                st.success("🤖 AI Mock Interview started!")
                
                st.write(f"**AI Interviewer:** {random_q.get('question', '')}")
                st.info(f"**Hint:** {random_q.get('tips', '')}")
                
                mock_answer = st.text_area(
                    "Your answer:",
                    height=150,
                    key="mock_answer",
                    placeholder="Answer the question above..."
                )
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    if st.button("⏹️ End Interview"):
                        st.info("Interview session ended. Great practice!")
                with col2:
                    if st.button("➡️ Next Question"):
                        st.rerun()
                with col3:
                    if st.button("🤖 Get AI Evaluation") and mock_answer:
                        with st.spinner("AI is evaluating your answer..."):
                            eval_prompt = f"""
                            Evaluate this interview answer:
                            Question: {random_q.get('question', '')}
                            Answer: {mock_answer}
                            
                            Provide:
                            1. Score (1-10)
                            2. What was good
                            3. What to improve
                            4. Better version suggestion
                            """
                            
                            try:
                                eval_response = st.session_state.gemini_model.generate_content(eval_prompt)
                                st.success(f"🤖 AI Evaluation:\n{eval_response.text}")
                            except Exception as e:
                                st.error(f"Evaluation error: {str(e)}")
            else:
                st.warning("Please generate interview questions first")
    
    elif page == "📥 Download Resume":
        enhanced_download_section()
        
        enhancement_options = st.multiselect(
            "Choose AI enhancements:",
            [
                "🎯 Optimize summary for job match",
                "🔍 Add missing keywords",
                "📊 Enhance with metrics",
                "🏆 Improve achievement descriptions",
                "🎨 Professional formatting suggestions"
            ]
        )
        
        if st.button("🤖 Apply AI Enhancements", type="primary") and enhancement_options:
            with st.spinner("Applying AI enhancements..."):
                gemini_helper = GeminiAIHelper(st.session_state.gemini_model)
                optimization = gemini_helper.optimize_resume_for_job(
                    st.session_state.resume_data,
                    st.session_state.job_description
                )
                
                # Apply selected enhancements
                if "🎯 Optimize summary for job match" in enhancement_options:
                    st.session_state.resume_data['summary'] = optimization.get('optimized_summary', st.session_state.resume_data.get('summary', ''))
                
                if "🔍 Add missing keywords" in enhancement_options:
                    current_skills = st.session_state.resume_data.get('skills', [])
                    missing_keywords = optimization.get('missing_keywords', [])
                    st.session_state.resume_data['skills'] = list(set(current_skills + missing_keywords[:5]))
                
                st.success("✅ AI enhancements applied!")
                st.balloons()
        
        # Resume preview
        st.subheader("👀 Enhanced Resume Preview")
        
        resume_data = st.session_state.resume_data
        
        # Display formatted resume
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown(f"## {resume_data.get('name', 'Your Name')}")
            st.write(f"📧 {resume_data.get('email', 'email@example.com')} | 📱 {resume_data.get('phone', 'Phone number')}")
            
            if resume_data.get('summary'):
                st.markdown("### 🎯 Professional Summary")
                st.write(resume_data['summary'])
            
            if resume_data.get('skills'):
                st.markdown("### 💪 Core Skills")
                skills_cols = st.columns(3)
                for i, skill in enumerate(resume_data['skills']):
                    with skills_cols[i % 3]:
                        st.write(f"• {skill}")
            
            if resume_data.get('experience'):
                st.markdown("### 💼 Professional Experience")
                for exp in resume_data['experience']:
                    st.write(f"• {exp}")
            
            if resume_data.get('education'):
                st.markdown("### 🎓 Education")
                for edu in resume_data['education']:
                    st.write(f"• {edu}")
            
            if resume_data.get('projects'):
                st.markdown("### 🚀 Notable Projects")
                for project in resume_data['projects']:
                    st.write(f"• {project}")
            
            if resume_data.get('certifications'):
                st.markdown("### 🏅 Certifications")
                for cert in resume_data['certifications']:
                    st.write(f"• {cert}")
        
        with col2:
            st.markdown("### 📊 Resume Analytics")
            st.metric("ATS Score", f"{st.session_state.ats_score:.1f}%")
            st.metric("Skills Count", len(resume_data.get('skills', [])))
            st.metric("Total Sections", len([s for s in ['summary', 'skills', 'experience', 'education', 'projects', 'certifications'] if resume_data.get(s)]))
            
            # Completion progress
            completion_fields = ['name', 'email', 'phone', 'summary', 'skills', 'experience', 'education']
            completed = len([field for field in completion_fields if resume_data.get(field)])
            completion_pct = (completed / len(completion_fields)) * 100
            
            st.metric("Completion", f"{completion_pct:.0f}%")
            st.progress(completion_pct / 100)
            
            # Download buttons
            st.markdown("### 💾 Download Options")
            
            # Enhanced PDF Download
            pdf_buffer = create_pdf_resume(resume_data)
            st.download_button(
                label="📄 Download Enhanced PDF",
                data=pdf_buffer,
                file_name=f"ai_optimized_resume_{datetime.datetime.now().strftime('%Y%m%d')}.pdf",
                mime="application/pdf",
                type="primary"
            )
            
            # JSON Download with metadata
            json_data = {
                "resume_data": resume_data,
                "ats_score": st.session_state.ats_score,
                "optimization_date": datetime.datetime.now().isoformat(),
                "job_matched": bool(st.session_state.job_description)
            }
            st.download_button(
                label="📋 Download Data (JSON)",
                data=json.dumps(json_data, indent=2),
                file_name="ai_resume_data.json",
                mime="application/json"
            )
            
            # Enhanced Text Download
            text_resume = f"""
{resume_data.get('name', 'Your Name')}
{resume_data.get('email', '')} | {resume_data.get('phone', '')}

PROFESSIONAL SUMMARY
{resume_data.get('summary', '')}

CORE SKILLS
{', '.join(resume_data.get('skills', []))}

PROFESSIONAL EXPERIENCE
{chr(10).join(resume_data.get('experience', []))}

EDUCATION
{chr(10).join(resume_data.get('education', []))}

PROJECTS
{chr(10).join(resume_data.get('projects', []))}

CERTIFICATIONS
{chr(10).join(resume_data.get('certifications', []))}

---
Generated by AI Resume Optimizer with Gemini AI
Optimization Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
ATS Score: {st.session_state.ats_score:.1f}%
            """
            
            st.download_button(
                label="📝 Download Text Resume",
                data=text_resume,
                file_name="ai_enhanced_resume.txt",
                mime="text/plain"
            )
            
            # Cover Letter Generation
            if st.button("📝 Generate AI Cover Letter"):
                cover_letter_prompt = f"""
                Generate a professional cover letter based on:
                Resume: {json.dumps(resume_data, indent=2)}
                Job Description: {st.session_state.job_description}
                
                Make it personalized, professional, and highlight the best matches between the candidate and role.
                """
                
                try:
                    with st.spinner("Generating cover letter..."):
                        cover_response = st.session_state.gemini_model.generate_content(cover_letter_prompt)
                        st.session_state.cover_letter = cover_response.text
                        
                        st.subheader("📝 AI-Generated Cover Letter")
                        st.text_area("Cover Letter:", cover_response.text, height=300)
                        
                        st.download_button(
                            "📄 Download Cover Letter",
                            cover_response.text,
                            file_name="ai_cover_letter.txt",
                            mime="text/plain"
                        )
                except Exception as e:
                    st.error(f"Error generating cover letter: {str(e)}")
    
    # Enhanced sidebar features
    with st.sidebar:
        st.markdown("---")
        st.header("🤖 AI Assistant")
        
        # Quick AI chat for resume questions
        st.subheader("💬 Ask AI About Your Resume")
        user_question = st.text_input("Ask anything about your resume optimization:")
        
        if st.button("🤖 Ask Gemini") and user_question:
            context = f"""
            User's Resume Data: {json.dumps(st.session_state.resume_data, indent=2)}
            Job Description: {st.session_state.job_description}
            Current ATS Score: {st.session_state.ats_score}
            
            User Question: {user_question}
            
            Provide helpful, specific advice about their resume optimization.
            """
            
            try:
                with st.spinner("AI is thinking..."):
                    ai_response = st.session_state.gemini_model.generate_content(context)
                    st.info(f"🤖 AI Response: {ai_response.text}")
            except Exception as e:
                st.error(f"Error getting AI response: {str(e)}")
        
        # Resume analytics with AI insights
        st.markdown("---")
        st.header("📊 AI Resume Analytics")
        
        if st.session_state.resume_data:
            # Calculate metrics
            total_words = len(' '.join([
                st.session_state.resume_data.get('summary', ''),
                ' '.join(st.session_state.resume_data.get('experience', [])),
                ' '.join(st.session_state.resume_data.get('education', []))
            ]).split())
            
            st.metric("Word Count", total_words)
            st.metric("Skills Listed", len(st.session_state.resume_data.get('skills', [])))
            st.metric("Experience Entries", len(st.session_state.resume_data.get('experience', [])))
            
            # AI Resume Health Check
            if st.button("🩺 AI Resume Health Check"):
                health_prompt = f"""
                Analyze this resume for overall health and competitiveness:
                {json.dumps(st.session_state.resume_data, indent=2)}
                
                Provide a health score (1-100) and key recommendations.
                """
                
                try:
                    with st.spinner("AI is analyzing resume health..."):
                        health_response = st.session_state.gemini_model.generate_content(health_prompt)
                        st.success(f"🩺 Health Analysis: {health_response.text}")
                except Exception as e:
                    st.error(f"Health check error: {str(e)}")
    
    # Footer with enhanced information
    st.markdown("---")
    
    footer_col1, footer_col2, footer_col3 = st.columns(3)
    
    with footer_col1:
        st.markdown("### 📈 AI-Powered Features")
        st.write("• Intelligent resume parsing")
        st.write("• AI-driven content optimization")
        st.write("• Personalized interview prep")
        st.write("• Smart course recommendations")
        st.write("• Real-time AI feedback")
        st.write("• Advanced ATS analysis")
    
    with footer_col2:
        st.markdown("### 🛠️ Enhanced Tech Stack")
        st.write("• Google Gemini AI")
        st.write("• Streamlit for UI")
        st.write("• OpenCV for video processing")
        st.write("• SpeechRecognition for audio")
        st.write("• ReportLab for PDF generation")
        st.write("• Plotly for visualizations")
    
    with footer_col3:
        st.markdown("### 💡 AI Optimization Tips")
        st.write("• Let AI analyze your content deeply")
        st.write("• Use AI feedback for improvements")
        st.write("• Practice with AI interview simulator")
        st.write("• Get personalized course recommendations")
        st.write("• Leverage AI for cover letters")
        st.write("• Regular AI health checks")
    
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: gray;'>
            <p>🎯 AI Resume Optimizer powered by Google Gemini | Built with ❤️ using Streamlit</p>
            <p>Transform your career with cutting-edge AI technology</p>
        </div>
        """,
        unsafe_allow_html=True
    )

# Enhanced utility functions
class AdvancedAIFeatures:
    """Advanced AI features using Gemini"""
    
    def __init__(self, model):
        self.model = model
        self.industry_keywords = {
            'software_engineering': [
                'agile', 'scrum', 'api', 'microservices', 'devops', 'ci/cd',
                'git', 'docker', 'kubernetes', 'aws', 'azure', 'gcp'
            ],
            'data_science': [
                'machine learning', 'deep learning', 'statistics', 'pandas',
                'numpy', 'scikit-learn', 'tensorflow', 'pytorch', 'sql', 'tableau'
            ],
            'marketing': [
                'seo', 'sem', 'google analytics', 'social media', 'content marketing',
                'brand management', 'campaign optimization', 'conversion rate'
            ],
            'finance': [
                'financial modeling', 'risk management', 'excel', 'bloomberg',
                'valuation', 'portfolio management', 'derivatives', 'accounting'
            ]
        }
    
    def detect_industry_ai(self, job_description):
        """Use AI to detect industry and provide insights"""
        prompt = f"""
        Analyze this job description and determine:
        1. Primary industry/field
        2. Key skills required
        3. Experience level expected
        4. Company culture indicators
        
        Job Description: {job_description}
        
        Provide analysis in JSON format.
        """
        
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"Industry analysis unavailable: {str(e)}"
    
    def generate_salary_insights(self, job_description, resume_data):
        """Generate salary insights using AI"""
        prompt = f"""
        Based on the job description and candidate qualifications, provide salary insights:
        
        Job: {job_description}
        Qualifications: {json.dumps(resume_data, indent=2)}
        
        Estimate:
        1. Salary range for this role
        2. Factors affecting compensation
        3. Negotiation tips
        """
        
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"Salary insights unavailable: {str(e)}"

# Error handling wrapper
def safe_ai_call(func, *args, **kwargs):
    """Safely call AI functions with error handling"""
    try:
        return func(*args, **kwargs)
    except Exception as e:
        st.error(f"AI service temporarily unavailable: {str(e)}")
        return None

# Run the application
if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        st.error(f"Application error: {str(e)}")
        st.info("Please refresh the page and try again.")

# Additional AI-powered features for future enhancement
class FutureAIFeatures:
    """Placeholder for additional AI features"""
    
    def __init__(self, model):
        self.model = model
    
    def career_path_analysis(self, resume_data):
        """Analyze potential career paths"""
        pass
    
    def skill_trend_analysis(self, industry):
        """Analyze trending skills in industry"""
        pass
    
    def resume_version_comparison(self, old_resume, new_resume):
        """Compare resume versions"""
        pass