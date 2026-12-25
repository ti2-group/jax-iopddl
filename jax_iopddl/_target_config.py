"""Transcode XLA's pinned CUDA target protobuf at the compiler boundary."""

from functools import lru_cache
from importlib.resources import files

from google.protobuf import descriptor_pb2, descriptor_pool, json_format, message_factory, text_format
from google.protobuf.descriptor import FieldDescriptor


@lru_cache(maxsize=1)
def _target_type():
    schema = descriptor_pb2.FileDescriptorSet.FromString(
        files("jax_iopddl").joinpath("cuda_target.desc").read_bytes()
    )
    pool = descriptor_pool.DescriptorPool()
    for definition in schema.file:
        pool.Add(definition)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("stream_executor.GpuTargetConfigProto"))


def _parse(config):
    message = _target_type()()
    if isinstance(config, str):
        return text_format.Parse(config, message)
    return json_format.ParseDict(config, message)


def _numbers(value, field):
    # Protobuf JSON serializes 64-bit integers as strings for JavaScript.
    # The calibration is read in Python, where JSON integers stay exact.
    if field.message_type is not None:
        if field.message_type.full_name.startswith("google.protobuf."):
            return value
        if field.message_type.GetOptions().map_entry:
            entry = field.message_type.fields_by_name["value"]
            return {key: _numbers(item, entry) for key, item in value.items()}
        return {
            key: _field_numbers(item, field.message_type.fields_by_name[key])
            for key, item in value.items()
        }
    if field.type in (FieldDescriptor.TYPE_INT64, FieldDescriptor.TYPE_UINT64,
                      FieldDescriptor.TYPE_SINT64, FieldDescriptor.TYPE_FIXED64,
                      FieldDescriptor.TYPE_SFIXED64):
        return int(value)
    return value


def _field_numbers(value, field):
    if isinstance(value, list):
        return [_numbers(item, field) for item in value]
    return _numbers(value, field)


def to_object(config):
    message = _parse(config)
    data = json_format.MessageToDict(message, preserving_proto_field_name=True)
    return {
        name: _field_numbers(value, message.DESCRIPTOR.fields_by_name[name])
        for name, value in data.items()
    }


def to_text(config):
    return text_format.MessageToString(_parse(config))
