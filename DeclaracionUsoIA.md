# Declaración de uso de inteligencia artificial

## 1. Propósito del uso de inteligencia artificial

Durante el desarrollo del proyecto **Modelo-IA-AR** se usaron herramientas de inteligencia artificial como apoyo de consulta, análisis, programación y documentación. El proyecto consiste en un detector de objetos SSD-MobileNetV2 entrenado desde cero y en una aplicación Android de realidad aumentada que lo usa.

Las herramientas participaron en distintas etapas y con papeles diferentes, que se describen a continuación. En varias de ellas generaron código del proyecto. Esa generación siempre partió de las instrucciones del equipo, y el equipo revisó, aprobó y probó cada resultado antes de incorporarlo. Las decisiones sobre el problema, los datos, los experimentos y la entrega fueron del equipo.

## 2. Herramientas utilizadas y papel en cada etapa

### 2.1. Preparación de las instrucciones para los agentes: GPT

El equipo describió en lenguaje natural el contexto del proyecto, sus objetivos y el plan de trabajo. **GPT** se usó para convertir esas descripciones en textos formales y estructurados. Esos textos fueron los mensajes iniciales con los que se estableció el contexto y el plan para los agentes de las etapas siguientes.

### 2.2. Etapa inicial, estructura base del proyecto: Claude Sonnet 5.5 mediante Claude Code

El integrante propietario del repositorio generó la estructura inicial del proyecto con **Claude Sonnet 5.5**, mediante Claude Code. Esa base incluía el pipeline de datos, el modelo, el entrenamiento, la evaluación y la exportación a TFLite. En esta etapa también se elaboraron guías de referencia de uso interno para el equipo, que no forman parte de la entrega.

### 2.3. Primeras etapas de entrenamiento: Gemini 3.8 Flash integrado en Google Antigravity IDE

En las primeras etapas de experimentación, **Gemini 3.8 Flash**, integrado en el IDE Google Antigravity, actuó como consultor técnico. Su papel abarcó:

- explicar los conceptos del detector: arquitectura SSD, anchors y métricas de evaluación;
- orientar la configuración del entorno de entrenamiento con GPU en WSL2;
- apoyar la organización del reparto de datos entre entrenamiento y validación;
- proponer ajustes iniciales al diseño de anchors y a los aumentos de datos;
- interpretar los primeros entrenamientos y registrarlos en la bitácora.

Parte de los diagnósticos de esta etapa se revisaron y corrigieron en la etapa siguiente. Ese cambio de criterio quedó documentado en la bitácora del proyecto.

### 2.4. Análisis, corrección y desarrollo de la aplicación: Claude Sonnet 5.5 mediante Claude Code (extensión de VS Code)

Cuando los resultados indicaban un problema en los datos, el equipo volvió a usar **Claude Sonnet 5.5**, mediante la extensión de Claude Code para VS Code, como agente de consulta y análisis. Su papel fue:

- **Análisis y diagnóstico**: auditar los datos y el pipeline e investigar las causas del bajo rendimiento con diagnósticos de solo lectura. Interpretar los resultados de los entrenamientos que ejecutaba el equipo.
- **Preparación de experimentos**: proponer correcciones y, una vez autorizadas, prepararlas en el código como experimentos controlados de un factor a la vez, verificados con pruebas unitarias.
- **Aplicación de realidad aumentada**: desarrollar la aplicación Android por etapas. Cada etapa se planteó, se aprobó y la probó el equipo en el dispositivo antes de pasar a la siguiente.
- **Documentación**: mantener las bitácoras y redactar el README, las licencias y atribuciones, el protocolo de pruebas y esta declaración.

El trabajo con este agente siguió reglas fijadas por el equipo. El agente no ejecutaba entrenamientos, que lanzaba siempre el equipo. Ningún cambio en el código, los datos o la documentación se hacía sin autorización previa. En los análisis se distinguían los hechos verificados de las hipótesis.

## 3. Trabajo realizado por el equipo

El equipo definió el problema, las cinco categorías y la arquitectura, y decidió entrenar el modelo desde cero, sin pesos preentrenados.

La construcción del dataset y el entrenamiento del modelo, que son los componentes que el proyecto exige presentar como trabajo propio, los realizó íntegramente el equipo, sin herramientas de IA:

- **Recolección de los datos**: el equipo tomó todas las fotografías del dataset, y también revisó y seleccionó las imágenes de fondo que se incorporaron.
- **Etiquetado**: todas las cajas de todo el dataset se etiquetaron a mano.
- **Entrenamiento**: el equipo ejecutó todos los entrenamientos, evaluaciones y exportaciones del modelo.

Además, el equipo se encargó directamente de:

- probar la aplicación en el dispositivo y obtener las evidencias de las pruebas;
- tomar las decisiones finales: el modelo que usa la aplicación, el umbral de confianza, los experimentos que se hacían y el contenido de la entrega.

## 4. Responsabilidad sobre el trabajo

El equipo es responsable del contenido completo del proyecto: las decisiones de diseño, el código incorporado, la ejecución de los experimentos, la interpretación de los resultados y la selección de los archivos entregados.

El enunciado del proyecto permite usar herramientas de asistencia mediante IA, siempre que los integrantes sean responsables de comprender y justificar el código, los experimentos y los resultados entregados. De acuerdo con esa condición, los integrantes conocen el funcionamiento del código incorporado, incluido el que se generó con ayuda de las herramientas, y pueden explicar y justificar las decisiones, los experimentos y los resultados del proyecto.

Las propuestas y el código que produjeron las herramientas de inteligencia artificial se trataron como sugerencias que había que revisar y contrastar con los requisitos del proyecto, con los datos y con los resultados obtenidos. Las respuestas de los modelos no se consideraron, por sí solas, prueba de que algo fuera correcto. Las métricas que se reportan provienen de entrenamientos y evaluaciones ejecutados por el equipo.

## 5. Evidencia y privacidad

Esta declaración describe las herramientas utilizadas y el papel que tuvo cada una. No incluye conversaciones, enlaces a sesiones privadas, datos de cuentas personales ni los archivos de contexto que se prepararon para los agentes.

La evidencia técnica del proyecto está en el código, las pruebas, los resultados archivados y las bitácoras del repositorio, que registran el desarrollo y las decisiones tomadas.

## 6. Síntesis del uso

- **GPT**: estructuró los mensajes iniciales de contexto y plan de trabajo para los agentes, a partir de las descripciones del equipo.
- **Claude Sonnet 5.5 (Claude Code)**: generó la estructura base inicial del proyecto.
- **Gemini 3.8 Flash (integrado en Google Antigravity IDE)**: fue el consultor técnico de las primeras etapas de entrenamiento y configuración.
- **Claude Sonnet 5.5 (Claude Code, extensión de VS Code)**: se encargó del análisis y del diagnóstico, de la preparación de experimentos controlados, del desarrollo de la aplicación de RA y de la documentación.

El uso de estas herramientas fue de consulta, análisis y apoyo a la implementación, siempre bajo la dirección y la aprobación del equipo, que conserva la responsabilidad sobre el desarrollo, la validación y la entrega final.
