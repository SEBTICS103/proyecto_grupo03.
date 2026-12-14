# Prueba con personas ajenas al grupo (E6)

Mínimo **5 personas** que no sean del grupo. Una fila por persona en `pruebas_usuarios.csv`.
Luego ejecute `python -m heladas.usabilidad` (calcula tasa de éxito, tiempo mediano y SUS).

## Tarea (la misma para todas)

> «Averigua si esta noche puede helar en tu chacra de **papa en floración** en **Jauja** y qué debes hacer.
> Hoy la mínima fue 1 °C, la máxima 17 °C, el cielo está despejado y casi no hay viento.»

- **Tarea completada = 1** si la persona llega sola al resultado y entiende el nivel de riesgo; **0** si necesitó ayuda.
- **tiempo_s**: segundos desde el primer mensaje hasta ver el resultado.
- No ayude ni explique mientras prueban; anote lo que observe en `comentarios`.
- Pregunte al final: «¿Qué te dijo el asistente que debías hacer?» (verifica que entendieron).
- Pida consentimiento verbal y **no anote nombres**: use P1, P2…

## Escala de usabilidad SUS (1 = totalmente en desacuerdo, 5 = totalmente de acuerdo)

1. Creo que me gustaría usar este asistente con frecuencia.
2. Encontré el asistente innecesariamente complejo.
3. Pensé que el asistente era fácil de usar.
4. Creo que necesitaría ayuda de una persona técnica para usarlo.
5. Encontré que las funciones estaban bien integradas.
6. Pensé que había demasiada inconsistencia en el asistente.
7. Imagino que la mayoría de la gente aprendería a usarlo rápidamente.
8. Encontré el asistente muy incómodo de usar.
9. Me sentí con mucha confianza usándolo.
10. Necesité aprender muchas cosas antes de poder usarlo.

## Mejoras hechas a partir de lo observado (llenar después de las pruebas)

| Problema observado | Persona(s) | Mejora aplicada | Evidencia (commit / captura) |
|---|---|---|---|
| | | | |
