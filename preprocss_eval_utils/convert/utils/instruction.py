from .constant import NER, RE, SR


instruction_mapper = {
    NER
    + "en": "You are an expert in named entity recognition. Please extract entities that match the schema definition from the input. Return an empty list if the entity type does not exist. Please respond in the format of a JSON string.",
    RE
    + "en": "You are an expert in relationship extraction. Please extract relationship triples that match the schema definition from the input. Return an empty list for relationships that do not exist. Please respond in the format of a JSON string.",
    SR
    + "en": "You are an expert in relationship extraction. Please extract relationship that include in the schema definition from the input. Return an empty list if no possibile relationship in the input document. Please respond in the format of a JSON string.",
}


def get_schema_type(task, schema):
    if task == NER or task == RE or task == SR:
        return schema


def get_label(task, schema):
    if task == NER or task == RE:
        return schema
