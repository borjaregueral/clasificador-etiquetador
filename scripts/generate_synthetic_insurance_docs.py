#!/usr/bin/env python3
"""Generación de documentos sintéticos (estilo OCR) para el dominio asegurador.

El script crea documentos en castellano que simulan distintos tipos de
expedientes habituales en compañías de seguros. Cada documento está compuesto
por cabeceras, bloques textuales, tablas y notas que emulan formatos reales y
además se inyecta ruido tipográfico típico de procesos OCR (sustituciones,
caracteres perdidos, saltos de línea aleatorios, etc.).
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

# ---------------------------------------------------------------------------
# Catálogos de valores auxiliares
# ---------------------------------------------------------------------------
COMPANIES = [
    "Seguros Atlante",
    "Proteccion Integral Iberica",
    "AutoGarantia Express",
    "Hispania Aseguradora",
    "Mutualidad Urbana",
    "Mediterranean Insurance",
]
CITIES = ["Madrid", "Barcelona", "Valencia", "Sevilla", "Bilbao", "Zaragoza", "La Coruña"]
VEHICLES = [
    "Seat Leon 1.6 TDI",
    "Renault Clio Intens",
    "BMW Serie 3 320d",
    "Toyota Corolla Hybrid",
    "Audi A3 Sportback",
    "Mercedes Clase C 220d",
]
PARTS = [
    "paragolpes delantero",
    "faro derecho LED",
    "capo",
    "puerta trasera",
    "aleta izquierda",
    "sensor radar frontal",
    "parabrisas térmico",
]
SCENARIOS = [
    "colision por alcance en retencion",
    "impacto lateral en interseccion",
    "salida de via con vuelco parcial",
    "alcance en cadena bajo lluvia",
    "colision fronto-lateral",
]
COVERAGES = [
    "responsabilidad civil obligatoria y voluntaria",
    "todo riesgo con franquicia 300 EUR",
    "terceros ampliado con lunas y robo",
    "asistencia en viaje 0 km",
    "vehiculo de sustitucion",
]
OPERATIONS = [
    "sustitucion de piezas danadas",
    "alineado y calibracion de sensores",
    "pintado completo del panel",
    "diagnosis electronica y reset de centralitas",
    "verificacion post-reparacion en carretera",
]
MEDICAL_DIAGNOSES = [
    "latigazo cervical",
    "contusion en hombro derecho",
    "esguince leve de tobillo",
    "lumbalgia mecanica",
    "contractura paravertebral",
]
MEDICAL_TREATMENTS = [
    "reposo relativo y analgesia",
    "fisioterapia 10 sesiones",
    "vendaje funcional",
    "antiinflamatorio 600mg cada 8h",
    "rehabilitacion con ejercicios guiados",
]
CLAIM_PHASES = [
    "recepcion",
    "apertura de expediente",
    "valoracion pericial",
    "oferta motivada",
    "cierre",
]
CONTACT_RESULTS = [
    "llamada atendida",
    "no contesta",
    "correo enviado",
    "documentacion pendiente",
    "visita perito confirmada",
]
LEGAL_REFERENCES = [
    "art. 16 Ley de Contrato de Seguro",
    "clausula 5 Condiciones Particulares",
    "Real Decreto 8/2004 (Baremo)",
    "art. 76 Ley de Contrato de Seguro",
]
WARRANTY_NOTES = [
    "Garantia sobre reparacion: 12 meses o 20.000 km",
    "Se recomienda inspeccion tras 1.000 km",
    "Piezas originales con certificacion OEM",
]
PENDING_DOCS = [
    "justificante de pago de franquicia",
    "fotografias adicionales del vehiculo",
    "denuncia policial",
    "presupuesto comparativo del taller propio",
]

CHAR_REPLACEMENTS = {
    "o": "0",
    "O": "0",
    "l": "1",
    "i": "1",
    "I": "1",
    "s": "5",
    "S": "5",
    "b": "6",
    "g": "9",
    "B": "8",
    "A": "4",
}

# ---------------------------------------------------------------------------
# Utilidades de formato
# ---------------------------------------------------------------------------

def format_money(amount: float) -> str:
    """Formatea importes en estilo español (coma decimal)."""
    return f"{amount:0.2f}".replace(".", ",")


def render_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(str(cell)))

    def fmt_row(row_cells: Sequence[str]) -> str:
        padded = [str(cell).ljust(widths[idx]) for idx, cell in enumerate(row_cells)]
        return " | ".join(padded)

    separator = "-+-".join("-" * w for w in widths)
    table_lines = [fmt_row(headers), separator]
    table_lines.extend(fmt_row(row) for row in rows)
    return "\n".join(table_lines)


def render_bullet_list(items: Sequence[str]) -> str:
    return "\n".join(f"- {item}" for item in items)


def random_plate() -> str:
    return f"{random.randint(1000, 9999)} {random.choice(['BCD', 'XYZ', 'JHK', 'LMN', 'PRS', 'TUV'])}"


def random_nif() -> str:
    return f"{random.randint(10_000_000, 99_999_999)}{random.choice('ABCDEFGHIJKLMNOPQRSTUVWXYZ')}"


def random_phone() -> str:
    return f"+34 9{random.randint(10_000_000, 99_999_999)}"


def random_date(start: datetime, end: datetime) -> datetime:
    delta = end - start
    return start + timedelta(days=random.randint(0, max(delta.days, 1)))


def ocr_noise(text: str, replacement_prob: float = 0.015, drop_prob: float = 0.005, space_prob: float = 0.008, upper_prob: float = 0.008) -> str:
    """Introduce ruido de OCR realista en el texto proporcionado."""
    noisy_chars: List[str] = []
    for ch in text:
        if ch == "\n":
            noisy_chars.append(ch)
            continue
        if random.random() < drop_prob:
            continue
        if random.random() < replacement_prob and ch in CHAR_REPLACEMENTS:
            ch = CHAR_REPLACEMENTS[ch]
        if random.random() < upper_prob:
            ch = ch.upper()
        if random.random() < space_prob:
            noisy_chars.append(" ")
        noisy_chars.append(ch)
    # Inserta saltos de línea aleatorios tras espacios (reducido)
    final_chars: List[str] = []
    for ch in noisy_chars:
        final_chars.append(ch)
        if ch == " " and random.random() < 0.008:
            final_chars.append("\n")
    return "".join(final_chars)


# ---------------------------------------------------------------------------
# Generadores de secciones dinámicas
# ---------------------------------------------------------------------------

def make_parts_table() -> str:
    rows = []
    for _ in range(random.randint(3, 6)):
        qty = random.choice([1, 1, 2])
        unit_price = round(random.uniform(45, 420), 2)
        total = qty * unit_price
        rows.append(
            [
                f"REF-{random.randint(1000, 9999)}",
                random.choice(PARTS),
                str(qty),
                format_money(unit_price),
                format_money(total),
            ]
        )
    return render_table(["REF", "CONCEPTO", "UDS", "IMPORTE", "TOTAL"], rows)


def make_operations_table() -> str:
    rows = []
    for op in random.sample(OPERATIONS, k=random.randint(3, len(OPERATIONS))):
        hours = random.randint(1, 5)
        cost = round(random.uniform(25, 65) * hours, 2)
        rows.append([
            op,
            f"{hours} h",
            format_money(cost),
        ])
    return render_table(["OPERACION", "DURACION", "IMPORTE"], rows)


def make_medical_table() -> str:
    rows = []
    for diagnosis in random.sample(MEDICAL_DIAGNOSES, k=3):
        treatment = random.choice(MEDICAL_TREATMENTS)
        followup = f"{random.randint(5, 20)} dias"
        rows.append([diagnosis, treatment, followup])
    return render_table(["DIAGNOSTICO", "TRATAMIENTO", "REVISION"], rows)


def make_contact_log() -> str:
    rows = []
    base_date = datetime.now() - timedelta(days=7)
    for day_offset in range(random.randint(2, 5)):
        date = base_date + timedelta(days=day_offset)
        rows.append([
            date.strftime("%d/%m/%Y"),
            random.choice(["telefono", "correo", "sms"]),
            random.choice(CONTACT_RESULTS),
        ])
    return render_table(["FECHA", "CANAL", "RESULTADO"], rows)


def make_claim_timeline() -> str:
    current = datetime.now() - timedelta(days=random.randint(10, 60))
    timeline = []
    for phase in CLAIM_PHASES:
        timeline.append(f"{current.strftime('%d/%m/%Y')} - {phase}")
        current += timedelta(days=random.randint(1, 4))
    return "\n".join(timeline)


def make_policy_table() -> str:
    rows = []
    for coverage in random.sample(COVERAGES, k=random.randint(3, len(COVERAGES))):
        rows.append([
            coverage,
            random.choice(["incluido", "franquicia", "excluido parcial"]),
            random.choice(LEGAL_REFERENCES),
        ])
    return render_table(["COBERTURA", "ESTADO", "REFERENCIA"], rows)


@dataclass
class CategoryTemplate:
    headers: Sequence[str]
    body: Sequence[str]
    footers: Sequence[str]


CATEGORY_DEFINITIONS: Dict[str, CategoryTemplate] = {
    "factura_taller": CategoryTemplate(
        headers=[
            "FACTURA DE REPARACION DE VEHICULO",
            "FACTURA Nº {invoice_number}",
            "DOCUMENTO FISCAL ORIGINAL",
        ],
        body=[
            "DATOS DEL TALLER:\nTaller Autorizado: {company}\nNIF/CIF: {nif}\nDireccion: {address}\nTelefono: {phone}\nRegistro Mercantil: RM-{assessor_id}",
            "DATOS DEL CLIENTE:\nCliente: {customer}\nDNI/NIE: {dni}\nDireccion cliente: {address}\nTelefono contacto: {phone}",
            "DATOS DEL VEHICULO:\nMatricula: {plate}\nModelo: {vehicle}\nFecha ingreso: {inspection_date}\nKilometraje: {mileage} km\nOrden de trabajo: {work_order}",
            "DESCRIPCION DE TRABAJOS REALIZADOS:\n{operations_description}\n\nPARTIDAS DE REPARACION:\n{parts_table}",
            "RESUMEN DE COSTES:\n - Mano de obra especializada: {labour_total} EUR\n - Materiales y pintura: {paint_total} EUR\n - Verificacion y calibracion ADAS: {adas_cost} EUR\n - Descuento comercial aplicado: {discount_note} EUR\n - Otros gastos (transporte piezas): {transport_cost} EUR",
            "OBSERVACIONES TECNICAS:\n{shop_notes}\n\nGARANTIA DE REPARACION:\n{warranty_details}",
            "CERTIFICACIONES:\n - Todas las piezas utilizadas son originales del fabricante\n - Reparacion realizada segun especificaciones tecnicas del fabricante\n - Control de calidad superado satisfactoriamente\n - Taller certificado ISO 9001:2015",
        ],
        footers=[
            "LIQUIDACION FISCAL:\nBase imponible: {base_amount} EUR\nIVA (21%): {vat_amount} EUR\nTOTAL A PAGAR: {total_amount} EUR",
            "CONDICIONES DE PAGO:\nForma de pago: {payment_method}\nPlazo: {payment_terms}\nVencimiento: {due_date}",
            "Firma y sello del taller\n_____________________\nResponsable tecnico: {assessor}",
        ],
    ),
    "informe_pericial": CategoryTemplate(
        headers=[
            "INFORME PERICIAL TECNICO DE VALORACION DE DAÑOS",
            "EXPEDIENTE SINIESTRO: {claim_id}",
            "COMPAÑIA ASEGURADORA: {company}",
        ],
        body=[
            "DATOS DEL PERITO:\nPerito tasador: {assessor}\nNumero colegiado: {assessor_id}\nEspecialidad: Automoviles y vehiculos industriales\nTelefono: {phone}\nEmail: {assessor}@peritosautomovil.es",
            "DATOS DE LA INSPECCION:\nFecha y hora: {inspection_date} a las {inspection_time}\nLugar de inspeccion: {city}\nCircunstancias: {weather_conditions}\nPresentes en inspeccion: {attendees}",
            "DATOS DEL VEHICULO SINIESTRADO:\nPropietario: {customer}\nMatricula: {plate}\nMarca y modelo: {vehicle}\nAño fabricacion: {vehicle_year}\nColor: {vehicle_color}\nKilometraje: {mileage} km",
            "DESCRIPCION DEL SINIESTRO:\nFecha del siniestro: {event_date}\nLugar: {city}\nCircunstancias: {scenario}\nDescripcion detallada:\n{accident_description}",
            "INSPECCION Y HALLAZGOS:\n{inspection_findings}\n\nANALISIS DE DAÑOS:\n{damage_analysis}\n\nCOMPATIBILidad CON LO DECLARADO: {compatibility_analysis}",
            "VALORACION ECONOMICA:\n{operations_table}\n\nRESUMEN DE COSTES:\nMano de obra: {labour_total} EUR\nPiezas y materiales: {parts_cost} EUR\nOtros conceptos: {other_costs} EUR",
            "DOCUMENTACION FOTOGRAFICA:\n{photo_documentation}\n\nDOCUMENTOS ADJUNTOS:\n{attachments}",
        ],
        footers=[
            "CONCLUSIONES DEL PERITO:\nTipo de reparacion: {repair_type}\nViabilidad economica: {economic_viability}\nTiempo estimado: {repair_time} dias laborables\nCOSTE TOTAL ESTIMADO: {total_amount} EUR",
            "OBSERVACIONES ADICIONALES:\n{additional_notes}",
            "Fecha emision: {report_date}\nFirma del perito tasador:\n_____________________\n{assessor}\nColegiado nº {assessor_id}",
        ],
    ),
    "parte_accidente": CategoryTemplate(
        headers=[
            "DECLARACION AMISTOSA DE ACCIDENTE DE TRAFICO",
            "CONSTAT EUROPEO - ESPAÑA",
            "NUMERO DE SINIESTRO: {claim_id}",
        ],
        body=[
            "DATOS DEL ACCIDENTE:\nFecha: {event_date}\nHora aproximada: {accident_time}\nLugar: {accident_location}\nCodigo postal: {postal_code}\nCondiciones meteorologicas: {weather_conditions}",
            "VEHICULO A - CONDUCTOR:\nNombre: {driver_a}\nDNI: {dni_a}\nDireccion: {address_a}\nTelefono: {phone_a}\nPermiso conducir: {license_a}\nFecha caducidad: {license_expiry_a}",
            "VEHICULO A - DATOS:\nMatricula: {plate_a}\nMarca y modelo: {vehicle_a}\nCompañia seguro: {insurance_a}\nPoliza: {policy_a}\nVigencia: {policy_expiry_a}",
            "VEHICULO B - CONDUCTOR:\nNombre: {driver_b}\nDNI: {dni_b}\nDireccion: {address_b}\nTelefono: {phone_b}\nPermiso conducir: {license_b}\nFecha caducidad: {license_expiry_b}",
            "VEHICULO B - DATOS:\nMatricula: {plate_b}\nMarca y modelo: {vehicle_b}\nCompañia seguro: {insurance_b}\nPoliza: {policy_b}\nVigencia: {policy_expiry_b}",
            "CIRCUNSTANCIAS DEL ACCIDENTE:\n{circumstances_detailed}\n\nDESCRIPCION DE LOS HECHOS:\n{accident_narrative}",
            "DAÑOS VEHICULO A:\n{damage_description_a}\n\nDAÑOS VEHICULO B:\n{damage_description_b}",
            "LESIONES DECLARADAS:\nVehiculo A: {injuries_a}\nVehiculo B: {injuries_b}\n\nATENCION MEDICA: {medical_attention}",
        ],
        footers=[
            "TESTIGOS PRESENCIALES:\n{witness_details}",
            "INTERVENCION AUTORIDADES:\n{authorities_intervention}",
            "FIRMAS Y CONFORMIDAD:\nConductor A: _______________\nConductor B: _______________\nFecha y lugar: {event_date}, {city}",
        ],
    ),
    "poliza_auto": CategoryTemplate(
        headers=[
            "POLIZA DE SEGURO DE AUTOMOVILES",
            "CONDICIONES PARTICULARES DEL CONTRATO",
            "COMPAÑIA: {company}",
        ],
        body=[
            "DATOS DEL TOMADOR Y ASEGURADO:\nTomador/Pagador: {customer}\nDNI/NIE: {dni}\nDireccion: {address}\nTelefono: {phone}\nEmail: {customer_email}\nFecha nacimiento: {birth_date}",
            "DATOS DEL VEHICULO ASEGURADO:\nMarca y modelo: {vehicle}\nMatricula: {plate}\nAño fabricacion: {vehicle_year}\nColor: {vehicle_color}\nKilometraje anual estimado: {annual_mileage} km\nValor vehiculo: {vehicle_value} EUR",
            "COBERTURAS CONTRATADAS:\n{policy_table}\n\nCLAUSULAS ESPECIALES:\n{special_clauses}",
            "CONDICIONES ECONOMICAS:\nPrima neta anual: {net_premium} EUR\nRecargos y tasas: {taxes_fees} EUR\nConsorcio Compensacion: {consortium_fee} EUR\nPRIMA TOTAL ANUAL: {total_amount} EUR",
            "FRACCIONAMIENTO Y FORMA DE PAGO:\nModalidad: {fraction}\nForma de pago: {payment_method}\nCuenta cargo: {bank_account}\nFecha efecto: {start_date}",
            "BENEFICIARIOS Y DESIGNACIONES:\nBeneficiario RC: Los que por ley correspondan\nTaller concertado: {preferred_workshop}\nCentro medico concertado: {medical_center}",
        ],
        footers=[
            "VIGENCIA DEL CONTRATO:\nInicio: {start_date} a las 00:00 horas\nFin: {end_date} a las 24:00 horas",
            "OBSERVACIONES PARTICULARES:\n{policy_notes}",
            "Poliza emitida electronicamente\nCodigo verificacion: {verification_code}",
        ],
    ),
    "atestado_policial": CategoryTemplate(
        headers=[
            "CUERPO DE LA GUARDIA CIVIL",
            "ATESTADO DE INVESTIGACION DE ACCIDENTE DE TRAFICO",
            "DILIGENCIAS DE INSTRUCCION - EXPEDIENTE: {claim_id}",
        ],
        body=[
            "UNIDAD ACTUANTE:\nComandancia: {region}\nUnidad: {unit}\nAgente instructor: {assessor}\nNumero profesional: {officer_id}\nFecha actuacion: {inspection_date}",
            "HECHOS INVESTIGADOS:\nFecha siniestro: {event_date}\nHora aproximada: {accident_time}\nLugar exacto: {accident_location}, {city}\nCaracteristicas via: {road_characteristics}",
            "VEHICULOS IMPLICADOS:\nVEHICULO A - Conductor: {driver_a}\nDNI: {dni_a}\nMatricula: {plate_a}\nModelo: {vehicle_a}\nSeguro: {insurance_a}\n\nVEHICULO B - Conductor: {driver_b}\nDNI: {dni_b}\nMatricula: {plate_b}\nModelo: {vehicle_b}\nSeguro: {insurance_b}",
            "DESCRIPCION DE LOS HECHOS:\n{accident_narrative}\n\nCIRCUNSTANCIAS CONCURRENTES:\n{investigation_circumstances}",
            "ACTUACIONES PRACTICADAS:\n{actions_log}\n\nPRUEBAS REALIZADAS:\n{tests_performed}",
            "LESIONES Y DAÑOS:\nPersonas: {casualties_summary}\nVehiculo A: {damage_description_a}\nVehiculo B: {damage_description_b}\nOtros bienes: {other_damages}",
            "TESTIGOS E INFORMACION ADICIONAL:\n{witness_statements}\n\nDOCUMENTACION INTERVENIDA:\n{seized_documents}",
        ],
        footers=[
            "DILIGENCIAS COMPLEMENTARIAS:\n{additional_procedures}",
            "CONCLUSIONES PRELIMINARES:\n{preliminary_conclusions}",
            "El presente atestado se eleva a la autoridad judicial competente\n\nFecha: {report_date}\nEl Agente Instructor\n_________________\n{assessor}\nGuardia Civil nº {officer_id}",
        ],
    ),
    "comunicacion_siniestro": CategoryTemplate(
        headers=[
            "COMUNICACION DE SINIESTRO",
            "AVISO AL ASEGURADO",
        ],
        body=[
            "Estimado/a {customer}",
            "Hemos registrado el siniestro {claim_id} en fase {claim_phase}",
            "Historial de contactos:\n{contact_log}",
            "Documentacion pendiente:\n{pending_documents}",
        ],
        footers=[
            "Departamento de Siniestros",
            "Telefono de atencion: {phone} | Horario: {contact_hours}",
        ],
    ),
    "informe_medico": CategoryTemplate(
        headers=[
            "PARTE DE LESIONES",
            "INFORME MEDICO DE URGENCIAS",
        ],
        body=[
            "Paciente: {customer} - DNI {dni}",
            "Diagnostico principal: {diagnosis}",
            "Resumen clinico:\n{medical_summary}",
            "Tratamientos prescritos:\n{medical_table}",
        ],
        footers=[
            "Alta medica provisional",
            "Firma facultativo: {assessor}",
        ],
    ),
    "recibo_pago": CategoryTemplate(
        headers=[
            "RECIBO DE PAGO",
            "COMPROBANTE TRANSFERENCIA",
        ],
        body=[
            "Pagador: {customer}",
            "Concepto: {concept}",
            "Detalle de importes:\n{payment_breakdown}",
            "Fecha valor: {event_date} | Metodo: {payment_method}",
        ],
        footers=[
            "Entidad bancaria: {bank}",
            "Referencia operacion: {claim_id}",
        ],
    ),
    "presupuesto_reparacion": CategoryTemplate(
        headers=[
            "PRESUPUESTO DE REPARACION",
            "NUMERO DE PROPUESTA: {proposal_id}",
        ],
        body=[
            "Vehiculo: {vehicle} - Matricula {plate}",
            "Operaciones propuestas:\n{operations_table}",
            "Coste piezas estimado: {base_amount} EUR",
            "Observaciones: {shop_notes}",
        ],
        footers=[
            "Validez del presupuesto: {due_date}",
            "Firma responsable taller",
        ],
    ),
    "carta_reclamacion": CategoryTemplate(
        headers=[
            "CARTA DE RECLAMACION",
            "ESCRITO AL DEFENSOR DEL ASEGURADO",
        ],
        body=[
            "A la atencion de {company}",
            "Motivo principal: {concept}",
            "Solicito revision del expediente {claim_id}",
            "Argumentos presentados:\n{claim_arguments}",
        ],
        footers=[
            "Sin otro particular",
            "Firma: {customer}",
        ],
    ),
}


# ---------------------------------------------------------------------------
# Construcción de contexto para renderizar plantillas
# ---------------------------------------------------------------------------

def random_currency_amount(min_value: int = 120, max_value: int = 6500) -> float:
    return round(random.uniform(min_value, max_value), 2)


def base_context() -> Dict[str, str]:
    today = datetime.now()
    future_date = today + timedelta(days=random.randint(10, 120))
    start_policy = random_date(datetime(2021, 1, 1), datetime.now())
    end_policy = start_policy + timedelta(days=random.randint(90, 365))

    base_amount = random_currency_amount(450, 3200)
    vat_amount = round(base_amount * 0.21, 2)
    total_amount = base_amount + vat_amount

    labour_total = random_currency_amount(180, 950)
    paint_total = random_currency_amount(80, 420)
    adas_cost = random_currency_amount(150, 350)
    transport_cost = random_currency_amount(25, 75)
    parts_cost = random_currency_amount(200, 800)
    other_costs = random_currency_amount(50, 150)

    ctx = {
        "invoice_number": f"{datetime.now().year}-{random.randint(10000, 99999)}",
        "company": random.choice(COMPANIES),
        "address": f"Calle {random.choice(['Mayor', 'Gran Via', 'Alcala', 'Aragon', 'Velazquez'])} {random.randint(1, 200)}, {random.choice(CITIES)}",
        "customer": random.choice([
            "Juan Garcia Perez",
            "Maria Rodriguez Lopez",
            "Luis Fernandez Ruiz",
            "Cristina Martinez",
            "Ana Lopez Sanchez",
            "Carlos Gomez Diaz",
        ]),
        "nif": random_nif(),
        "dni": random_nif(),
        "plate": random_plate(),
        "plate_a": random_plate(),
        "plate_b": random_plate(),
        "work_order": f"OT-{random.randint(1000, 9999)}",
        "assessor": random.choice([
            "Antonio Fernandez",
            "Laura Sanz",
            "Miguel Alvarez",
            "Silvia Campos",
        ]),
        "assessor_id": f"{random.randint(10000, 99999)}",
        "inspection_date": random_date(datetime(2022, 1, 1), datetime.now()).strftime("%d/%m/%Y"),
        "event_date": random_date(datetime(2022, 1, 1), datetime.now()).strftime("%d/%m/%Y"),
        "due_date": future_date.strftime("%d/%m/%Y"),
        "city": random.choice(CITIES),
        "scenario": random.choice(SCENARIOS),
        "repair_type": random.choice(["viable", "economica", "parcial"]),
        "claim_id": f"SIN-{random.randint(2020, 2024)}-{random.randint(100000, 999999)}",
        "claim_phase": random.choice(CLAIM_PHASES),
        "witness": random.choice(["no consta", "camaras de trafico", "peaton identificado", "taxista presente"]),
        "coverage": random.choice(COVERAGES),
        "fraction": random.choice(["mensual", "trimestral", "anual"]),
        "vehicle": random.choice(VEHICLES),
        "circumstances": random.choice([
            "frenada brusca en retencion",
            "invasion de carril contrario",
            "maniobra de estacionamiento",
            "incorporacion sin ceder el paso",
        ]),
        "unit": random.choice([
            "Destacamento Trafico km 15",
            "Equipo Atestados Madrid Centro",
            "Unidad Territorial Norte",
        ]),
        "contact_center": random.choice([
            "Centro de Atencion 900",
            "Gestoria Integral",
            "Canal Express",
        ]),
        "phone": random_phone(),
        "diagnosis": random.choice(MEDICAL_DIAGNOSES),
        "concept": random.choice([
            "disconformidad con oferta",
            "retraso en pago",
            "denegacion de cobertura",
            "solicitud de indemnizacion complementaria",
        ]),
        "base_amount": format_money(base_amount),
        "vat_amount": format_money(vat_amount),
        "total_amount": format_money(total_amount),
        "labour_total": format_money(labour_total),
        "paint_total": format_money(paint_total),
        "adas_cost": format_money(adas_cost),
        "transport_cost": format_money(transport_cost),
        "parts_cost": format_money(parts_cost),
        "other_costs": format_money(other_costs),
        "discount_note": f"-{format_money(random_currency_amount(20, 80))}",
        "payment_method": random.choice(["transferencia", "tarjeta corporativa", "domiciliacion"]),
        "warranty_note": random.choice(WARRANTY_NOTES),
        "bank": random.choice([
            "Banco Hispano",
            "Caja Rural",
            "Cooperativa de Credito",
            "Banco Atlantico",
        ]),
        "contact_hours": random.choice([
            "Lunes a Viernes 08:00-20:00",
            "Lunes a Sabado 09:00-18:00",
        ]),
        "proposal_id": f"PR-{random.randint(2000, 9999)}",
        "driver_a": random.choice([
            "Juan Martinez",
            "Pedro Lopez",
            "Carmen Diaz",
            "Sergio Ramos",
        ]),
        "driver_b": random.choice([
            "Maria Gomez",
            "Lucia Perez",
            "Andres Molina",
            "Sara Ruiz",
        ]),
        "damage_a": random.choice([
            "parachoques y capot",
            "faros y parrilla",
            "lateral derecho completo",
        ]),
        "damage_b": random.choice([
            "porton y paragolpes",
            "puerta trasera",
            "aletas traseras",
        ]),
        "mileage": f"{random.randint(15000, 180000):,}".replace(",", "."),
        "vehicle_year": str(random.randint(2015, 2024)),
        "vehicle_color": random.choice(["Blanco", "Negro", "Gris metalizado", "Azul oscuro", "Rojo", "Plata"]),
        "inspection_time": f"{random.randint(9, 18)}:{random.choice(['00', '15', '30', '45'])}",
        "weather_conditions": random.choice([
            "Soleado, visibilidad buena",
            "Nublado, sin precipitaciones",
            "Lluvia ligera",
            "Condiciones normales"
        ]),
        "attendees": random.choice([
            "Propietario vehiculo y perito",
            "Conductor y representante compañia",
            "Solo perito tasador"
        ]),
        "accident_time": f"{random.randint(8, 22)}:{random.choice(['00', '15', '30', '45'])}",
        "accident_location": f"{random.choice(['Calle', 'Avenida', 'Plaza'])} {random.choice(['del Sol', 'Mayor', 'de la Paz', 'Real', 'Central'])} {random.randint(1, 200)}",
        "postal_code": f"{random.randint(28000, 28999)}",
        "dni_a": random_nif(),
        "dni_b": random_nif(),
        "address_a": f"Calle {random.choice(['Serrano', 'Goya', 'Castellana'])} {random.randint(1, 100)}",
        "address_b": f"Calle {random.choice(['Princesa', 'Alcala', 'Bravo Murillo'])} {random.randint(1, 100)}",
        "phone_a": random_phone(),
        "phone_b": random_phone(),
        "license_a": f"ES-{random.randint(100000000, 999999999)}",
        "license_b": f"ES-{random.randint(100000000, 999999999)}",
        "license_expiry_a": (datetime.now() + timedelta(days=random.randint(30, 1095))).strftime("%d/%m/%Y"),
        "license_expiry_b": (datetime.now() + timedelta(days=random.randint(30, 1095))).strftime("%d/%m/%Y"),
        "vehicle_a": random.choice(VEHICLES),
        "vehicle_b": random.choice(VEHICLES),
        "insurance_a": random.choice(COMPANIES),
        "insurance_b": random.choice(COMPANIES),
        "policy_a": f"POL-{random.randint(1000000, 9999999)}",
        "policy_b": f"POL-{random.randint(1000000, 9999999)}",
        "policy_expiry_a": (datetime.now() + timedelta(days=random.randint(30, 365))).strftime("%d/%m/%Y"),
        "policy_expiry_b": (datetime.now() + timedelta(days=random.randint(30, 365))).strftime("%d/%m/%Y"),
        "circumstances_detailed": random.choice([
            "Colision por alcance durante retencion de trafico",
            "Impacto lateral en cruce con semaforo",
            "Maniobra de cambio de carril sin señalizacion",
            "Salida de calzada por perdida de control"
        ]),
        "accident_narrative": random.choice([
            "El vehiculo A circulaba por la via principal cuando el vehiculo B no respeto la prioridad de paso, produciendose el impacto en el lateral derecho.",
            "Durante una retencion de trafico, el vehiculo B no pudo frenar a tiempo y alcanzo por detras al vehiculo A.",
            "Al realizar una maniobra de estacionamiento, el vehiculo A impacto con el vehiculo B que se encontraba correctamente aparcado."
        ]),
        "damage_description_a": f"Daños en {random.choice(['zona frontal', 'lateral derecho', 'parte trasera'])}: {random.choice(PARTS)}, estimacion inicial {format_money(random_currency_amount(800, 2500))} EUR",
        "damage_description_b": f"Daños en {random.choice(['zona frontal', 'lateral izquierdo', 'parte trasera'])}: {random.choice(PARTS)}, estimacion inicial {format_money(random_currency_amount(600, 2000))} EUR",
        "injuries_a": random.choice(["Ninguna declarada", "Molestias cervicales leves", "Contusion en brazo derecho"]),
        "injuries_b": random.choice(["Ninguna declarada", "Dolor lumbar", "Molestias en hombro izquierdo"]),
        "medical_attention": random.choice([
            "No ha sido necesaria",
            "Atencion en centro de salud",
            "Traslado a hospital para revision"
        ]),
        "witness_details": random.choice([
            "No hay testigos presenciales",
            f"Testigo: {random.choice(['Juan Perez', 'Maria Lopez', 'Carlos Garcia'])} - Tel: {random_phone()}",
            "Camaras de trafico disponibles"
        ]),
        "authorities_intervention": random.choice([
            "No ha intervenido autoridad",
            "Parte informativo Policia Local",
            "Atestado Guardia Civil de Trafico"
        ]),
        "payment_terms": random.choice(["Contado", "30 dias", "Financiacion 6 meses"]),
        "report_date": datetime.now().strftime("%d/%m/%Y"),
        "economic_viability": random.choice(["Viable", "Economicamente viable", "Reparacion aconsejable"]),
        "repair_time": str(random.randint(5, 15)),
        "additional_notes": random.choice([
            "Vehiculo en perfecto estado de mantenimiento",
            "Se recomienda sustitucion completa del elemento dañado",
            "Reparacion compatible con normativa vigente"
        ]),
        "compatibility_analysis": random.choice([
            "Completamente compatible con la declaracion",
            "Compatible con las circunstancias declaradas",
            "Los daños son coherentes con el siniestro"
        ]),
        "photo_documentation": "Se adjuntan 15 fotografias del vehiculo siniestrado mostrando todos los angulos y detalles de los daños",
        "operations_description": render_bullet_list([
            "Desmontaje y sustitucion de elementos dañados",
            "Enderezado y preparacion de superficies",
            "Aplicacion de imprimacion y pintura",
            "Montaje final y verificaciones"
        ]),
        "warranty_details": "Garantia completa por 24 meses o 40.000 km, lo que antes se cumpla, sobre todas las reparaciones realizadas",
        "damage_analysis": render_bullet_list([
            f"Impacto principal localizado en {random.choice(['zona frontal derecha', 'lateral izquierdo', 'area trasera'])}",
            "Deformaciones compatibles con impacto a velocidad moderada",
            "No se detectan daños estructurales graves",
            "Elementos de seguridad sin afectacion"
        ]),
        "accident_description": render_bullet_list([
            "Vehiculos circulando en el mismo sentido",
            "Condiciones de visibilidad adecuadas",
            "Pavimento en buen estado, seco",
            "No se detectan elementos que pudieran influir en el siniestro"
        ]),
        "customer_email": f"{random.choice(['juan', 'maria', 'carlos', 'ana'])}.{random.choice(['garcia', 'lopez', 'perez'])}@{random.choice(['gmail', 'hotmail', 'yahoo'])}.com",
        "birth_date": (datetime.now() - timedelta(days=random.randint(6570, 25550))).strftime("%d/%m/%Y"),  # 18-70 years old
        "annual_mileage": f"{random.randint(8000, 25000):,}".replace(",", "."),
        "vehicle_value": format_money(random_currency_amount(12000, 45000)),
        "net_premium": format_money(random_currency_amount(300, 1200)),
        "taxes_fees": format_money(random_currency_amount(50, 150)),
        "consortium_fee": format_money(random_currency_amount(15, 45)),
        "bank_account": f"ES{random.randint(10, 99)} {random.randint(1000, 9999)} {random.randint(1000, 9999)} {random.randint(1000000000, 9999999999)}",
        "preferred_workshop": random.choice([
            "Talleres Concertados Red Nacional",
            "AutoReparaciones Premium",
            "Servicio Oficial de Marca"
        ]),
        "medical_center": random.choice([
            "Centro Medico Mapfre",
            "Clinica Asisa",
            "Hospital Sanitas"
        ]),
        "verification_code": f"VER-{random.randint(100000, 999999)}",
        "region": random.choice(["Madrid", "Barcelona", "Valencia", "Andalucia"]),
        "officer_id": f"{random.randint(10000, 99999)}",
        "road_characteristics": random.choice([
            "Via urbana, calzada seca, buena visibilidad",
            "Carretera nacional, trazado recto, sin incidencias",
            "Via rapida urbana, trafico fluido"
        ]),
        "investigation_circumstances": render_bullet_list([
            "Condiciones meteorologicas normales",
            "Estado de los vehiculos adecuado",
            "No se detectan sustancias que alteren la conduccion",
            "Señalizacion vial correcta y visible"
        ]),
        "tests_performed": render_bullet_list([
            "Prueba de alcoholemia: NEGATIVA",
            "Inspeccion tecnica de vehiculos",
            "Medicion de distancias y huellas",
            "Toma de fotografias del lugar"
        ]),
        "casualties_summary": random.choice([
            "No se registran victimas mortales ni heridos graves",
            "Heridos leves trasladados a centro sanitario",
            "Solo daños materiales"
        ]),
        "other_damages": random.choice([
            "No se registran daños a terceros",
            "Daños menores en mobiliario urbano",
            "Sin afectacion a infraestructuras"
        ]),
        "witness_statements": random.choice([
            "Se recogen declaraciones de 2 testigos presenciales",
            "No se localizan testigos del suceso",
            "Declaracion del conductor del vehiculo no implicado"
        ]),
        "seized_documents": render_bullet_list([
            "Documentacion de los vehiculos implicados",
            "Permisos de conducir de los conductores",
            "Polizas de seguro vigentes"
        ]),
        "additional_procedures": render_bullet_list([
            "Remision de copia a Juzgado de Instruccion",
            "Notificacion a compañias aseguradoras",
            "Archivo de documentacion fotografica"
        ]),
        "preliminary_conclusions": random.choice([
            "Los hechos constituyen una infraccion del codigo de circulacion",
            "Se aprecia imprudencia leve en la conduccion",
            "Los daños son compatibles con la dinamica declarada"
        ]),
        "special_clauses": render_bullet_list([
            "Clausula de conduccion: Solo tomador y conyugue",
            "Franquicia variable segun edad del conductor",
            "Cobertura adicional de cristales sin franquicia"
        ]),
    }

    ctx.update(
        {
            "attachments": render_bullet_list(random.sample([
                "Croquis fotografico",
                "Presupuesto taller concertado",
                "Informe policial",
                "Acta de manifestaciones",
                "Hoja de encargo",
            ], k=3)),
            "inspection_findings": render_bullet_list([
                f"Daños localizados en {random.choice(['zona frontal', 'lateral izquierdo', 'zona trasera'])}",
                f"Compatibilidad con {random.choice(SCENARIOS)}",
                f"No se aprecian daños mecanicos {random.choice(['graves', 'aparentes'])}",
            ]),
            "parts_table": make_parts_table(),
            "operations_table": make_operations_table(),
            "medical_table": make_medical_table(),
            "contact_log": make_contact_log(),
            "claim_timeline": make_claim_timeline(),
            "policy_table": make_policy_table(),
            "pending_documents": render_bullet_list(random.sample(PENDING_DOCS, k=3)),
            "medical_summary": render_bullet_list([
                "Paciente consciente y orientado",
                "Dolor cervical a la palpacion",
                "Movilidad conservada con limitacion",
            ]),
            "actions_log": render_bullet_list([
                "toma de manifestaciones",
                "realizacion de croquis",
                "prueba de alcoholemia negativa",
                "reportaje fotografico",
            ]),
            "policy_notes": random.choice([
                "Franquicia aplicable segun clausula 5",
                "Cobertura de robo limitada a 12.000 EUR",
                "Aplican exclusiones por conduccion temeraria",
            ]),
            "shop_notes": random.choice([
                "Se requiere calibracion ADAS tras sustitucion parabrisas",
                "Pendiente de recibir pieza oficial en 3 dias",
                "Se recomienda alineacion completa tras reparacion",
            ]),
            "claim_arguments": render_bullet_list([
                "Se aportan facturas justificativas",
                "Perito propio valora daños superiores",
                "Se solicita reapertura para nueva oferta",
            ]),
            "payment_breakdown": render_table(
                ["CONCEPTO", "IMPORTE"],
                [
                    ["Indemnizacion principal", format_money(random_currency_amount(400, 1200))],
                    ["Intereses legales", format_money(random_currency_amount(10, 60))],
                    ["Retencion fiscal", format_money(random_currency_amount(5, 30))],
                ],
            ),
        }
    )

    ctx["start_date"] = start_policy.strftime("%d/%m/%Y")
    ctx["end_date"] = end_policy.strftime("%d/%m/%Y")
    return ctx

def render_document(category: str, template: CategoryTemplate) -> str:
    ctx = base_context()
    sections: List[str] = []
    header = random.choice(template.headers)
    sections.append(header.format(**ctx))

    body_blocks = [block.format(**ctx) for block in template.body]
    random.shuffle(body_blocks)
    sections.extend(body_blocks)

    footer_blocks = [block.format(**ctx) for block in template.footers]
    sections.extend(footer_blocks)

    content = "\n\n".join(sections)
    metadata_line = f"GENERATED: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    return ocr_noise(content + "\n\n" + metadata_line)


# ---------------------------------------------------------------------------
# Lógica principal de generación
# ---------------------------------------------------------------------------

def generate_documents(output_dir: Path, docs_per_category: int) -> Dict[str, List[str]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata: Dict[str, List[str]] = {}

    for category, template in CATEGORY_DEFINITIONS.items():
        category_dir = output_dir / category
        category_dir.mkdir(parents=True, exist_ok=True)
        file_list: List[str] = []

        for idx in range(docs_per_category):
            document_text = render_document(category, template)
            filename = f"{category}_{idx:04}.txt"
            filepath = category_dir / filename
            filepath.write_text(document_text, encoding="utf-8")
            file_list.append(str(filepath))

        metadata[category] = file_list

    return metadata


def write_metadata(metadata: Dict[str, List[str]], metadata_path: Path) -> None:
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with metadata_path.open("w", encoding="utf-8") as fp:
        for category, paths in metadata.items():
            for file_path in paths:
                record = {
                    "category": category,
                    "file_path": str(Path(file_path).as_posix()),
                }
                fp.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Genera documentos sintéticos aseguradores")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directorio raíz donde escribir los documentos",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("data/metadata.jsonl"),
        help="Ruta del archivo JSONL de metadata",
    )
    parser.add_argument(
        "--docs-per-category",
        type=int,
        default=120,
        help="Cantidad de documentos por categoría",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2024,
        help="Semilla aleatoria",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    metadata = generate_documents(args.output_dir, args.docs_per_category)
    write_metadata(metadata, args.metadata)

    total_docs = sum(len(paths) for paths in metadata.values())
    print(f"Documentos generados: {total_docs}")
    print(f"Categorías: {', '.join(metadata.keys())}")
    print(f"Metadata: {args.metadata}")


if __name__ == "__main__":
    main()
