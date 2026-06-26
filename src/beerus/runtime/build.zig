const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const core_mod = b.addModule("core", .{
        .root_source_file = b.path("core.zig"),
        .target = target,
        .optimize = optimize,
    });

    const tensor_mod = b.addModule("tensor", .{
        .root_source_file = b.path("tensor.zig"),
        .target = target,
        .optimize = optimize,
    });
    tensor_mod.addImport("core", core_mod);

    const math_mod = b.addModule("math", .{
        .root_source_file = b.path("math.zig"),
        .target = target,
        .optimize = optimize,
    });

    const string_mod = b.addModule("string", .{
        .root_source_file = b.path("string.zig"),
        .target = target,
        .optimize = optimize,
    });

    _ = core_mod;
    _ = tensor_mod;
    _ = math_mod;
    _ = string_mod;
}
