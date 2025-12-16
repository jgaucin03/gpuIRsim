/**
 * @file quad.vert
 * @brief Fullscreen quad vertex shader
 * 
 * Renders a fullscreen quad for displaying textures.
 * The quad covers the entire normalized device coordinates (-1 to 1).
 */

#version 330 core

layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aTexCoord;

out vec2 TexCoord;

void main() {
    gl_Position = vec4(aPos, 0.0, 1.0);
    TexCoord = aTexCoord;
}


