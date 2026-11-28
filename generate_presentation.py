"""
generate_presentation.py
Genera una presentación moderna en PowerPoint (.pptx) en formato 16:9 (Widescreen)
para la defensa del Proyecto Liga ABE Analytics (Universidad Pontificia Comillas - ICAI).
Incluye áreas reservadas (placeholders) para que el alumno pegue capturas de pantalla de la app.
"""

import sys
import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

def create_deck():
    prs = Presentation()
    # Configurar formato 16:9 Widescreen
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6] # layout en blanco
    
    # Paleta de colores Dark Mode profesional
    BG_DARK = RGBColor(11, 15, 25)        # #0B0F19
    CARD_BG = RGBColor(19, 28, 46)        # #131C2E
    BORDER_COLOR = RGBColor(36, 52, 71)   # #243447
    ACCENT_BLUE = RGBColor(56, 189, 248)  # #38BDF8
    PRIMARY_BLUE = RGBColor(37, 99, 235)  # #2563EB
    TEXT_WHITE = RGBColor(255, 255, 255)
    TEXT_MUTED = RGBColor(148, 163, 184)  # #94A3B8
    TEXT_LIGHT = RGBColor(203, 213, 225)  # #CBD5E1
    PLACEHOLDER_BG = RGBColor(23, 34, 54) # #172236
    PLACEHOLDER_BORDER = RGBColor(56, 189, 248) # #38BDF8
    GREEN_ACCENT = RGBColor(74, 222, 128) # #4ADE80
    
    def set_slide_background(slide):
        background = slide.background
        fill = background.fill
        fill.solid()
        fill.fore_color.rgb = BG_DARK

    def add_header(slide, title_text, category_text="PROYECTO LIGA ABE ANALYTICS"):
        # Categoría / Tag
        cat_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(11.7), Inches(0.4))
        tf_cat = cat_box.text_frame
        tf_cat.word_wrap = True
        p_cat = tf_cat.paragraphs[0]
        p_cat.text = category_text.upper()
        p_cat.font.size = Pt(10)
        p_cat.font.bold = True
        p_cat.font.color.rgb = ACCENT_BLUE
        
        # Título principal
        title_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.7), Inches(11.7), Inches(0.7))
        tf_title = title_box.text_frame
        tf_title.word_wrap = True
        p_title = tf_title.paragraphs[0]
        p_title.text = title_text
        p_title.font.size = Pt(22)
        p_title.font.bold = True
        p_title.font.color.rgb = TEXT_WHITE

    def add_image_placeholder(slide, left, top, width, height, instruction_text):
        # Marco para la captura de pantalla
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        shape.fill.solid()
        shape.fill.fore_color.rgb = PLACEHOLDER_BG
        shape.line.color.rgb = PLACEHOLDER_BORDER
        shape.line.width = Pt(1.5)
        
        tf = shape.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        p.text = "📷 ESPACIO PARA CAPTURA DE PANTALLA"
        p.font.size = Pt(13)
        p.font.bold = True
        p.font.color.rgb = ACCENT_BLUE
        
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        p2.text = f"\n{instruction_text}\n(Pega tu imagen directamente sobre este recuadro)"
        p2.font.size = Pt(10)
        p2.font.color.rgb = TEXT_MUTED

    # =========================================================================
    # DIAPOSITIVA 1: PORTADA
    # =========================================================================
    slide1 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide1)
    
    # Decoración geométrica sutil
    banner = slide1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.8), Inches(0.15), Inches(3.6))
    banner.fill.solid()
    banner.fill.fore_color.rgb = PRIMARY_BLUE
    banner.line.fill.background()
    
    title_box = slide1.shapes.add_textbox(Inches(1.2), Inches(1.7), Inches(11), Inches(3.8))
    tf1 = title_box.text_frame
    tf1.word_wrap = True
    
    p_tag = tf1.paragraphs[0]
    p_tag.text = "LIGA ABE · DIVISIÓN I VARONIL · TEMPORADA 2026-2027"
    p_tag.font.size = Pt(12)
    p_tag.font.bold = True
    p_tag.font.color.rgb = ACCENT_BLUE
    
    p_main = tf1.add_paragraph()
    p_main.text = "Liga ABE Analytics & Prediction"
    p_main.font.size = Pt(36)
    p_main.font.bold = True
    p_main.font.color.rgb = TEXT_WHITE
    
    p_sub = tf1.add_paragraph()
    p_sub.text = "Plataforma Inteligente de Visualización Interactiva, Modelado Predictivo y Visoría Táctica"
    p_sub.font.size = Pt(16)
    p_sub.font.color.rgb = TEXT_LIGHT
    
    p_meta = tf1.add_paragraph()
    p_meta.text = "\nAlumno: Jorge Alejandro Beltrán Rosales\nUniversidad Pontificia Comillas - ICAI\nAsignatura: Desarrollo de aplicaciones para la visualización de datos\nDocente: David Martín Corral Calvo"
    p_meta.font.size = Pt(12)
    p_meta.font.color.rgb = TEXT_MUTED

    # =========================================================================
    # DIAPOSITIVA 2: EL PROBLEMA
    # =========================================================================
    slide2 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide2)
    add_header(slide2, "El Problema: La Falta de Analítica en el Básquetbol Estudiantil", "CONTEXTO Y DESAFÍO")
    
    # Columna izquierda: Descripción del problema
    col_left = slide2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.2))
    col_left.fill.solid()
    col_left.fill.fore_color.rgb = CARD_BG
    col_left.line.color.rgb = BORDER_COLOR
    
    tf2 = col_left.text_frame
    tf2.word_wrap = True
    tf2.margin_left = Inches(0.3)
    tf2.margin_right = Inches(0.3)
    tf2.margin_top = Inches(0.3)
    
    p = tf2.paragraphs[0]
    p.text = "Desafíos Detectados en la Liga ABE:"
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = TEXT_WHITE
    
    bullets = [
        ("Datos Estáticos y Desconectados: ", "Las plataformas oficiales ofrecen resultados y estadísticas en tablas planas y PDF, sin capacidad analítica ni interactividad para el usuario."),
        ("Ausencia de Proyección Predictiva: ", "No existen modelos probabilísticos que calculen probabilidades reales de victoria considerando la inercia reciente y la ventaja de localía."),
        ("Visoría (Scouting) Rudimentaria: ", "Dificultad para comparar el impacto real de los atletas mediante métricas avanzadas (Offensive Rating, True Shooting %, Usage %)."),
        ("Brecha de Accesibilidad: ", "La analítica avanzada suele ser una 'caja negra'. Se requiere una interfaz intuitiva con explicaciones en lenguaje natural para que cualquier persona pueda entenderla.")
    ]
    
    for title, desc in bullets:
        p_b = tf2.add_paragraph()
        p_b.text = f"• {title}"
        p_b.font.size = Pt(11)
        p_b.font.bold = True
        p_b.font.color.rgb = ACCENT_BLUE
        
        p_d = tf2.add_paragraph()
        p_d.text = f"   {desc}"
        p_d.font.size = Pt(10)
        p_d.font.color.rgb = TEXT_LIGHT

    # Columna derecha: Espacio para captura del portal oficial o contraste
    add_image_placeholder(slide2, Inches(6.8), Inches(1.6), Inches(5.7), Inches(5.2), 
                          "Pegar captura comparativa o del portal tradicional ABE / Genius Sports mostrando las limitaciones iniciales.")

    # =========================================================================
    # DIAPOSITIVA 3: LA SOLUCIÓN
    # =========================================================================
    slide3 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide3)
    add_header(slide3, "La Solución: Dashboard Integral con Agente de IA", "PROPUESTA DE VALOR")
    
    col3_left = slide3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.2))
    col3_left.fill.solid()
    col3_left.fill.fore_color.rgb = CARD_BG
    col3_left.line.color.rgb = BORDER_COLOR
    
    tf3 = col3_left.text_frame
    tf3.word_wrap = True
    tf3.margin_left = Inches(0.3)
    tf3.margin_right = Inches(0.3)
    tf3.margin_top = Inches(0.3)
    
    p = tf3.paragraphs[0]
    p.text = "Pilares de la Solución Desarrollada:"
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = TEXT_WHITE
    
    sol_bullets = [
        ("Navegación Intuitiva Superior: ", "Estructurada en 4 módulos accesibles (Encuentro, Modelado, Tabla de Posiciones y Visoría de Jugadores)."),
        ("Interacción Ágil en 2 Pasos: ", "Filtro dinámico de fecha (con mes en letra) y selección del partido con despliegue instantáneo."),
        ("Agente Táctico de IA Bajo Demanda: ", "Botones interactivos que revelan la conclusión analítica mediante animación mecanografiada (streaming), respetando la autonomía del usuario."),
        ("Modo Nocturno de Alto Contraste: ", "Diseño visual profesional oscuro (#0B0F19 / #131C2E) con legibilidad óptima y ajuste dinámico de colores de equipo."),
        ("Actualización Automatizada: ", "Sincronización directa con API oficial y Genius Sports (313 atletas limpios, sin cuerpo técnico).")
    ]
    
    for title, desc in sol_bullets:
        p_b = tf3.add_paragraph()
        p_b.text = f"✔ {title}"
        p_b.font.size = Pt(11)
        p_b.font.bold = True
        p_b.font.color.rgb = GREEN_ACCENT
        
        p_d = tf3.add_paragraph()
        p_d.text = f"   {desc}"
        p_d.font.size = Pt(10)
        p_d.font.color.rgb = TEXT_LIGHT

    add_image_placeholder(slide3, Inches(6.8), Inches(1.6), Inches(5.7), Inches(5.2),
                          "Pegar captura de la vista general del Dashboard en Modo Nocturno (Encabezado y navegación superior).")

    # =========================================================================
    # DIAPOSITIVA 4: TECNOLOGÍAS UTILIZADAS
    # =========================================================================
    slide4 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide4)
    add_header(slide4, "Stack Tecnológico y Arquitectura del Sistema", "INGENIERÍA DEL SOFTWARE")
    
    # 4 tarjetas horizontales o 2 columnas
    cards_data = [
        ("Frontend & Interfaz", "Streamlit + CSS3", "Framework reactivo en Python. Diseño responsivo con temas oscuros, estados de sesión y efecto streaming de texto."),
        ("Visualización Interactiva", "Plotly (Graph Objects)", "Radares tácticos polares, velocímetro de probabilidad, evolución móvil de diferencial y cuadrantes Four Factors."),
        ("Visualización de Modelado", "Matplotlib & Seaborn", "Cumple requisito formal: Curvas ROC-AUC, matrices de confusión, coeficientes de regresión y curvas de calibración."),
        ("Machine Learning & Simulación", "Scikit-Learn + NumPy", "Rating ELO dinámico (+65 pts localía), Regresión Logística multivariable calibrada y Simulación estocástica Monte Carlo (N=500).")
    ]
    
    # Columna izquierda con las 4 tarjetas
    top_pos = 1.6
    for title, tech, desc in cards_data:
        box = slide4.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(top_pos), Inches(6.0), Inches(1.15))
        box.fill.solid()
        box.fill.fore_color.rgb = CARD_BG
        box.line.color.rgb = BORDER_COLOR
        
        tf = box.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.2)
        tf.margin_top = Inches(0.12)
        
        p1 = tf.paragraphs[0]
        p1.text = f"{title}: "
        p1.font.size = Pt(11)
        p1.font.bold = True
        p1.font.color.rgb = TEXT_WHITE
        
        run_tech = p1.add_run()
        run_tech.text = tech
        run_tech.font.bold = True
        run_tech.font.color.rgb = ACCENT_BLUE
        
        p2 = tf.add_paragraph()
        p2.text = desc
        p2.font.size = Pt(9.5)
        p2.font.color.rgb = TEXT_LIGHT
        
        top_pos += 1.35
        
    add_image_placeholder(slide4, Inches(7.2), Inches(1.6), Inches(5.3), Inches(5.2),
                          "Pegar diagrama de arquitectura o captura de componentes tecnológicos / terminal con suite de pruebas exitosas.")

    # =========================================================================
    # DIAPOSITIVA 5: MÓDULO 1 - ENCUENTRO DEL DÍA Y CONSEJO IA
    # =========================================================================
    slide5 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide5)
    add_header(slide5, "Módulo 1: Encuentro del Día, Pronóstico y Consejo IA", "EXPERIENCIA DE USUARIO")
    
    # Panel descriptivo izquierdo
    col5 = slide5.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.6), Inches(4.5), Inches(5.2))
    col5.fill.solid()
    col5.fill.fore_color.rgb = CARD_BG
    col5.line.color.rgb = BORDER_COLOR
    
    tf5 = col5.text_frame
    tf5.word_wrap = True
    tf5.margin_left = Inches(0.25)
    tf5.margin_right = Inches(0.25)
    tf5.margin_top = Inches(0.25)
    
    p = tf5.paragraphs[0]
    p.text = "Capacidades de la Pestaña 1:"
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = TEXT_WHITE
    
    pts5 = [
        "Filtro inteligente de jornada con fecha en español (ej. '18 de Septiembre de 2026').",
        "Tarjeta central de marcador con distinción automática entre juego 'Finalizado' y 'Programado'.",
        "Velocímetro interactivo de probabilidad de victoria con aguja y escala porcentual de alta visibilidad.",
        "Radar táctico comparativo de 6 dimensiones fundamentales.",
        "Botón 'Consejo IA': redacta el dictamen en streaming explicando factores clave de victoria o causas de derrota."
    ]
    for pt in pts5:
        p_item = tf5.add_paragraph()
        p_item.text = f"• {pt}"
        p_item.font.size = Pt(10)
        p_item.font.color.rgb = TEXT_LIGHT
        
    add_image_placeholder(slide5, Inches(5.6), Inches(1.6), Inches(6.9), Inches(5.2),
                          "Pegar captura de la pestaña 'Encuentro del Día': mostrando el marcador, el velocímetro, el radar y el botón de Consejo IA.")

    # =========================================================================
    # DIAPOSITIVA 6: MÓDULO 2 - VALIDACIÓN DEL MODELO CON MATPLOTLIB
    # =========================================================================
    slide6 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide6)
    add_header(slide6, "Módulo 2: Rigor Científico del Modelado (Matplotlib)", "MACHINE LEARNING")
    
    col6 = slide6.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.6), Inches(4.5), Inches(5.2))
    col6.fill.solid()
    col6.fill.fore_color.rgb = CARD_BG
    col6.line.color.rgb = BORDER_COLOR
    
    tf6 = col6.text_frame
    tf6.word_wrap = True
    tf6.margin_left = Inches(0.25)
    tf6.margin_right = Inches(0.25)
    tf6.margin_top = Inches(0.25)
    
    p = tf6.paragraphs[0]
    p.text = "Evaluación Estadística Formal:"
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = TEXT_WHITE
    
    pts6 = [
        "Banner superior de perfil universitario con selección dinámica de equipo y proyección estocástica.",
        "Curva ROC y Métrica AUC (0.88): Comprueba alta capacidad de discriminación frente al azar.",
        "Curva de Calibración: Demuestra fiabilidad de las probabilidades predichas (Brier Score < 0.16).",
        "Odds Ratios de Regresión Logística: Revela el peso exacto de la defensa, el ritmo y la localía.",
        "Simulador Monte Carlo (N=500): Histograma con probabilidades de clasificar a 'Ocho Grandes' o descender."
    ]
    for pt in pts6:
        p_item = tf6.add_paragraph()
        p_item.text = f"• {pt}"
        p_item.font.size = Pt(10)
        p_item.font.color.rgb = TEXT_LIGHT
        
    add_image_placeholder(slide6, Inches(5.6), Inches(1.6), Inches(6.9), Inches(5.2),
                          "Pegar captura de la pestaña 'Resultados del Modelado': mostrando los gráficos de Matplotlib (ROC, Coeficientes y Monte Carlo).")

    # =========================================================================
    # DIAPOSITIVA 7: MÓDULOS 3 Y 4 - CLASIFICACIÓN Y VISORÍA DE JUGADORES
    # =========================================================================
    slide7 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide7)
    add_header(slide7, "Módulos 3 y 4: Tabla General y Visoría de Jugadores (Scouting)", "ANÁLISIS DE PLANTILLAS")
    
    col7 = slide7.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.6), Inches(4.5), Inches(5.2))
    col7.fill.solid()
    col7.fill.fore_color.rgb = CARD_BG
    col7.line.color.rgb = BORDER_COLOR
    
    tf7 = col7.text_frame
    tf7.word_wrap = True
    tf7.margin_left = Inches(0.25)
    tf7.margin_right = Inches(0.25)
    tf7.margin_top = Inches(0.25)
    
    p = tf7.paragraphs[0]
    p.text = "Scouting y Posiciones:"
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = TEXT_WHITE
    
    pts7 = [
        "Tabla General de Clasificación: Cálculo dinámico de 19 universidades con Net Rating, rachas y diferenciales.",
        "Base de Datos Limpia: 313 atletas activos verificados (cuerpo técnico 100% filtrado).",
        "Gráfica de Dispersión (Minutos vs Puntos) y Top Anotadores por equipo.",
        "Ficha Individual: Estatura, peso, nacionalidad, dorsal y huella estadística polar.",
        "Herramienta Frente a Frente (H2H): Duelo posicional directo entre dos atletas rivales con radar comparativo doble y dictamen IA."
    ]
    for pt in pts7:
        p_item = tf7.add_paragraph()
        p_item.text = f"• {pt}"
        p_item.font.size = Pt(10)
        p_item.font.color.rgb = TEXT_LIGHT
        
    add_image_placeholder(slide7, Inches(5.6), Inches(1.6), Inches(6.9), Inches(5.2),
                          "Pegar captura de la pestaña 'Visoría de Jugadores': mostrando la comparativa frente a frente de jugadores y el radar dual.")

    # =========================================================================
    # DIAPOSITIVA 8: CONCLUSIONES Y CUMPLIMIENTO
    # =========================================================================
    slide8 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide8)
    add_header(slide8, "Conclusiones y Cumplimiento de Requisitos", "CIERRE DEL PROYECTO")
    
    col8_left = slide8.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.2))
    col8_left.fill.solid()
    col8_left.fill.fore_color.rgb = CARD_BG
    col8_left.line.color.rgb = BORDER_COLOR
    
    tf8 = col8_left.text_frame
    tf8.word_wrap = True
    tf8.margin_left = Inches(0.3)
    tf8.margin_right = Inches(0.3)
    tf8.margin_top = Inches(0.3)
    
    p = tf8.paragraphs[0]
    p.text = "Cumplimiento de Requisitos del Profesor:"
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = TEXT_WHITE
    
    reqs = [
        ("1. Python con Plotly (Mínimo): ", "Cumplido ampliamente en radares, velocímetros, dispersión y cuadrantes."),
        ("2. Visualizaciones con Matplotlib para Modelado: ", "Cumplido con curvas ROC, calibración probabilística, coeficientes Odds Ratio y Monte Carlo."),
        ("3. Interacción en 2-3 pasos para ver resultados: ", "Cumplido mediante selectores de fecha y encuentro en la cabecera."),
        ("4. Datos Oficiales y Reales: ", "Conexión en vivo con Liga ABE y Genius Sports."),
        ("5. Innovación con Agente IA: ", "Botones interactivos con explicaciones en lenguaje natural con animación.")
    ]
    for r_title, r_desc in reqs:
        p_r = tf8.add_paragraph()
        p_r.text = f"✔ {r_title}"
        p_r.font.size = Pt(11)
        p_r.font.bold = True
        p_r.font.color.rgb = GREEN_ACCENT
        
        p_rd = tf8.add_paragraph()
        p_rd.text = f"   {r_desc}"
        p_rd.font.size = Pt(10)
        p_rd.font.color.rgb = TEXT_LIGHT

    # Tarjeta de Preguntas & Respuestas
    col8_right = slide8.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.8), Inches(1.6), Inches(5.7), Inches(5.2))
    col8_right.fill.solid()
    col8_right.fill.fore_color.rgb = CARD_BG
    col8_right.line.color.rgb = BORDER_COLOR
    
    tf8_r = col8_right.text_frame
    tf8_r.word_wrap = True
    tf8_r.vertical_anchor = MSO_ANCHOR.MIDDLE
    
    p_q1 = tf8_r.paragraphs[0]
    p_q1.alignment = PP_ALIGN.CENTER
    p_q1.text = "¡Muchas Gracias por su Atención!"
    p_q1.font.size = Pt(26)
    p_q1.font.bold = True
    p_q1.font.color.rgb = ACCENT_BLUE
    
    p_q2 = tf8_r.add_paragraph()
    p_q2.alignment = PP_ALIGN.CENTER
    p_q2.text = "\n¿Preguntas o Comentarios?\n"
    p_q2.font.size = Pt(18)
    p_q2.font.color.rgb = TEXT_WHITE
    
    p_q3 = tf8_r.add_paragraph()
    p_q3.alignment = PP_ALIGN.CENTER
    p_q3.text = "Demostración Interactiva en Vivo Disponible\n\nUniversidad Pontificia Comillas - ICAI\nJorge Alejandro Beltrán Rosales"
    p_q3.font.size = Pt(12)
    p_q3.font.color.rgb = TEXT_MUTED

    # Guardar presentación
    output_path = "/Users/jorge/proyect-abe/Presentacion_Proyecto_ABE.pptx"
    prs.save(output_path)
    print(f"✅ Presentación generada exitosamente en: {output_path}")

if __name__ == "__main__":
    create_deck()
